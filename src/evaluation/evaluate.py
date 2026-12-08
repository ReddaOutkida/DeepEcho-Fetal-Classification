"""Comprehensive evaluation script on val (or one-time locked final test)."""

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader

from src.data.dataset import CLASS_TO_IDX, CLASSES, FetalPlanesDataset
from src.evaluation.error_gallery import save_confusion_figure, save_error_gallery
from src.evaluation.metrics import compute_metrics
from src.models.factory import build_model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate trained fetal plane classifier.")
    p.add_argument("--run-name", required=True)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--final-test", action="store_true")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--out-dir", type=Path, default=Path("results/eval"))
    return p.parse_args()


def enforce_test_guard(args: argparse.Namespace, ckpt_path: Path) -> None:
    """Refuse test evaluation unless --final-test is set and LOCK.json does not exist."""
    if args.split != "test":
        return
    if not args.final_test:
        raise SystemExit("REFUSED: --split test is forbidden without --final-test (one-time final evaluation only).")
    lock_path = Path("results/test_eval/LOCK.json")
    if lock_path.exists():
        raise SystemExit(f"REFUSED: final test lock already exists at {lock_path}; test split may only be evaluated once.")
    ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_payload = {
        "run_name": args.run_name,
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": ckpt_sha,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    lock_path.write_text(json.dumps(lock_payload, indent=2), encoding="utf-8")


def run_inference(ckpt_path: Path, split: str, batch_size: int, num_workers: int):
    """Load checkpoint on CPU and run deterministic forward passes on split."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_model(ckpt["args"]["model"], num_classes=len(CLASSES), pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    ds = FetalPlanesDataset(split, train=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    probs_list, y_true, y_pred = [], [], []
    with torch.no_grad():
        for xb, yb in loader:
            p = torch.softmax(model(xb), dim=1).numpy()
            probs_list.append(p)
            y_true.extend(yb.tolist())
            y_pred.extend(p.argmax(axis=1).tolist())
    return ds, np.vstack(probs_list), np.asarray(y_true), np.asarray(y_pred)


def build_predictions_df(ds: FetalPlanesDataset, probs: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, split: str) -> pd.DataFrame:
    """Join split metadata, image dimensions, and dataset-wide duplicate-hash label conflicts."""
    split_df = pd.read_csv("results/split/split.csv")
    stats_df = pd.read_csv("results/eda/image_stats.csv")[["Image_name", "width", "height", "mode"]]
    hashes_df = pd.read_csv("results/eda/image_hashes.csv")[["Image_name", "sha256"]]
    sub = split_df.iloc[ds.indices].reset_index(drop=True)
    assert (sub["split"] == split).all(), "Split filter mismatch."
    assert np.array_equal([CLASS_TO_IDX[p] for p in sub["Plane"]], y_true), "Dataset order/label mismatch."

    all_hashed = split_df[["Image_name", "Plane"]].merge(hashes_df, on="Image_name", how="inner")
    conflict_hashes = set(all_hashed.groupby("sha256")["Plane"].nunique().loc[lambda s: s > 1].index)
    meta = sub.merge(stats_df, on="Image_name", how="left", sort=False).merge(hashes_df, on="Image_name", how="left", sort=False)
    assert len(meta) == len(sub) and not meta[["width", "height", "mode", "sha256"]].isna().any().any(), "Metadata join mismatch."

    out = pd.DataFrame({
        "Image_name": meta["Image_name"],
        "Patient_num": meta["Patient_num"],
        "true": [CLASSES[i] for i in y_true],
        "pred": [CLASSES[i] for i in y_pred],
    })
    for idx, cls in enumerate(CLASSES):
        out[f"p_{cls.replace(' ', '_')}"] = probs[:, idx]
    out["confidence"] = probs.max(axis=1)
    for col in ["US_Machine", "Operator", "Brain_plane"]:
        out[col] = meta[col]
    out["resolution"] = meta["width"].astype(int).astype(str) + "x" + meta["height"].astype(int).astype(str)
    out["mode"] = meta["mode"]
    out["label_conflict"] = meta["sha256"].isin(conflict_hashes)
    return out


def patient_bootstrap(patient_ids: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, n_boot: int, seed: int) -> dict:
    """Resample PATIENTS with replacement because images within a patient are correlated and splitting is patient-level."""
    uniq_p, inv = np.unique(patient_ids, return_inverse=True)
    n_pat, k = len(uniq_p), len(CLASSES)
    cm_pat = np.zeros((n_pat, k, k), dtype=np.int64)
    np.add.at(cm_pat, (inv, y_true, y_pred), 1)
    rng = np.random.default_rng(seed)

    acc_b, bal_b, f1m_b = np.empty(n_boot), np.empty(n_boot), np.empty(n_boot)
    rec_b = np.full((n_boot, k), np.nan)
    f1c_b = np.full((n_boot, k), np.nan)
    zero_sup = np.zeros(k, dtype=int)
    for b in range(n_boot):
        c = cm_pat[rng.integers(0, n_pat, size=n_pat)].sum(axis=0)
        sup, pred_c, tp = c.sum(axis=1), c.sum(axis=0), np.diag(c)
        acc_b[b] = tp.sum() / c.sum()
        present = sup > 0
        zero_sup += (~present).astype(int)
        rec = np.where(present, np.divide(tp, sup, out=np.zeros(k), where=present), np.nan)
        denom = sup + pred_c
        f1 = np.where(present, np.divide(2.0 * tp, denom, out=np.zeros(k), where=denom > 0), np.nan)
        rec_b[b], f1c_b[b] = rec, f1
        bal_b[b], f1m_b[b] = np.nanmean(rec), np.nanmean(f1)

    ci = lambda a: [float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))]
    return {
        "n_boot": n_boot, "n_patients": int(n_pat), "macro_f1_ci95": ci(f1m_b),
        "balanced_accuracy_ci95": ci(bal_b), "accuracy_ci95": ci(acc_b),
        "per_class_recall_ci95": {CLASSES[i]: ci(rec_b[:, i]) for i in range(k)},
        "per_class_f1_ci95": {CLASSES[i]: ci(f1c_b[:, i]) for i in range(k)},
        "zero_true_sample_resamples": {CLASSES[i]: int(zero_sup[i]) for i in range(k)},
    }


def compute_slices(df: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    """Compute subgroup slice metrics marking per-class recalls with support < 20 as 'n<20'."""
    top5_res = set(df["resolution"].value_counts().head(5).index)
    work = df.copy()
    work["resolution_group"] = np.where(work["resolution"].isin(top5_res), work["resolution"], "other")
    rows = []
    for stype in ["US_Machine", "Operator", "resolution_group", "mode"]:
        for sval, idx in work.groupby(stype, sort=True).groups.items():
            idx_arr = np.asarray(list(idx))
            yt, yp = y_true[idx_arr], y_pred[idx_arr]
            present = sorted(np.unique(yt).tolist())
            row = {
                "slice_type": stype, "slice_value": sval,
                "n_images": int(len(idx_arr)), "n_patients": int(work.iloc[idx_arr]["Patient_num"].nunique()),
                "accuracy": float(accuracy_score(yt, yp)),
                "balanced_accuracy": float(balanced_accuracy_score(yt, yp)),
                "macro_f1_present": float(f1_score(yt, yp, labels=present, average="macro", zero_division=0)),
            }
            for c_idx, cls in enumerate(CLASSES):
                mask = yt == c_idx
                sup = int(mask.sum())
                row[f"recall_{cls.replace(' ', '_')}"] = "n<20" if sup < 20 else f"{float((yp[mask] == c_idx).mean()):.4f}"
            rows.append(row)
    return pd.DataFrame(rows)


def compute_calibration(probs: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, n_bins: int = 15) -> dict:
    """Compute unweighted NLL, 15-bin ECE, mean confidence, and accuracy."""
    conf = probs.max(axis=1)
    corr = (y_pred == y_true).astype(float)
    nll = float(-np.mean(np.log(np.clip(probs[np.arange(len(y_true)), y_true], 1e-12, 1.0))))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        mask = (conf >= edges[b]) & (conf <= edges[b + 1]) if b == 0 else (conf > edges[b]) & (conf <= edges[b + 1])
        if mask.any():
            ece += (mask.sum() / len(y_true)) * abs(float(corr[mask].mean()) - float(conf[mask].mean()))
    return {"nll": nll, "ece_15bins": float(ece), "mean_confidence": float(conf.mean()), "accuracy": float(corr.mean())}


def main() -> None:
    args = parse_args()
    ckpt_path = args.checkpoint or (Path("models") / args.run_name / "best.pt")
    enforce_test_guard(args, ckpt_path)

    ds, probs, y_true, y_pred = run_inference(ckpt_path, args.split, args.batch_size, args.num_workers)
    pred_df = build_predictions_df(ds, probs, y_true, y_pred, args.split)
    metrics = compute_metrics(y_true, y_pred, CLASSES)
    for i, cls in enumerate(CLASSES):
        yt_bin = (y_true == i).astype(int)
        metrics["per_class"][cls]["roc_auc_ovr"] = float(roc_auc_score(yt_bin, probs[:, i]))
        metrics["per_class"][cls]["avg_precision_ovr"] = float(average_precision_score(yt_bin, probs[:, i]))

    cfg_path = Path("results/runs") / args.run_name / "config.json"
    if args.split == "val" and cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if cfg.get("args", {}).get("subset") is None and "best_val_metrics" in cfg:
            logged_f1 = float(cfg["best_val_metrics"]["macro_f1"])
            print(f"Val parity check: computed_macro_f1={metrics['macro_f1']:.6f} vs logged={logged_f1:.6f}")
            assert abs(metrics["macro_f1"] - logged_f1) <= 1e-6, "Macro-F1 mismatch vs config.json"

    boot = patient_bootstrap(pred_df["Patient_num"].to_numpy(), y_true, y_pred, args.n_boot, args.seed)
    slices_df = compute_slices(pred_df, y_true, y_pred)
    calib = compute_calibration(probs, y_true, y_pred)

    out_dir = args.out_dir / args.run_name / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(out_dir / "predictions.csv", index=False)
    slices_df.to_csv(out_dir / "slices.csv", index=False)

    cm = np.asarray(metrics["confusion_matrix"])
    cm_pct = np.divide(cm * 100.0, cm.sum(axis=1, keepdims=True), out=np.zeros_like(cm, dtype=float), where=cm.sum(axis=1, keepdims=True) > 0)
    pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(out_dir / "confusion_matrix_counts.csv")
    pd.DataFrame(np.round(cm_pct, 2), index=CLASSES, columns=CLASSES).to_csv(out_dir / "confusion_matrix_pct.csv")
    save_confusion_figure(cm, CLASSES, out_dir / "confusion_matrix.png")

    err_mask = pred_df["true"] != pred_df["pred"]
    err_order = pred_df[err_mask].sort_values("confidence", ascending=False)
    err_cache_idx = ds.indices[err_order.index.to_numpy()]
    err_df = err_order.reset_index(drop=True)
    err_df.to_csv(out_dir / "errors.csv", index=False)
    err_pat = (
        err_df.groupby("Patient_num").agg(n_errors=("Image_name", "count"))
        .reset_index()
        .sort_values(["n_errors", "Patient_num"], ascending=[False, True])
    )
    err_pat.to_csv(out_dir / "errors_by_patient.csv", index=False)
    save_error_gallery(err_df, err_cache_idx, Path("data/processed/cache_240x336.npy"), out_dir / "errors.png", n=12)

    summary = {"run_name": args.run_name, "split": args.split, "metrics": metrics, "bootstrap": boot, "calibration": calib, "n_errors": int(len(err_df)), "top10_error_patients": err_pat.head(10).to_dict("records")}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Macro-F1={metrics['macro_f1']:.6f} (95% CI {boot['macro_f1_ci95'][0]:.6f}-{boot['macro_f1_ci95'][1]:.6f}) | Zero-support resamples={boot['zero_true_sample_resamples']}")
    print(f"Calibration: NLL={calib['nll']:.4f}, ECE={calib['ece_15bins']:.4f}, mean_conf={calib['mean_confidence']:.4f}, acc={calib['accuracy']:.4f}")
    print(f"Errors={len(err_df)} | Label conflicts in errors={int(err_df['label_conflict'].sum())} | Top patients:\n{err_pat.head(10).to_string(index=False)}")


if __name__ == "__main__":
    main()
