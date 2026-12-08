"""Verify PyTorch CPU vs ONNX Runtime CPUExecutionProvider parity on the validation split."""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from torch.utils.data import DataLoader

from src.data.dataset import CLASSES, FetalPlanesDataset
from src.models.factory import build_model


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for ONNX parity verification."""
    p = argparse.ArgumentParser(description="Check PyTorch vs ONNX Runtime parity on val split.")
    p.add_argument("--checkpoint", type=Path, default=Path("models/effb0_cw_s42/best.pt"))
    p.add_argument("--onnx", type=Path, default=Path("models/fetal_planes_effb0.onnx"))
    p.add_argument("--out-json", type=Path, default=Path("results/export/onnx_parity_val.json"))
    p.add_argument("--out-md", type=Path, default=Path("results/export/onnx_parity_val.md"))
    p.add_argument("--batch-size", type=int, default=32)
    return p.parse_args()


def softmax_np(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax on last axis."""
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def main() -> None:
    args = parse_args()
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = build_model(ckpt["args"]["model"], num_classes=len(CLASSES), pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Strictly val split only; never load test here.
    val_ds = FetalPlanesDataset("val", train=False)
    assert len(val_ds) == 1845, f"Expected 1845 val images, got {len(val_ds)}"
    split_df = pd.read_csv("results/split/split.csv")
    val_names = split_df.iloc[val_ds.indices]["Image_name"].tolist()
    loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    x_batches, y_true_list, pt_logits_list = [], [], []
    with torch.no_grad():
        for xb, yb in loader:
            x_batches.append(xb.numpy())
            y_true_list.extend(yb.tolist())
            pt_logits_list.append(model(xb).numpy())

    x_all = np.concatenate(x_batches, axis=0)
    y_true = np.asarray(y_true_list)
    pt_logits = np.vstack(pt_logits_list)

    sess = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
    assert sess.get_providers()[0] == "CPUExecutionProvider", f"Unexpected ORT providers: {sess.get_providers()}"
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    # Warmup one batch before timing ORT CPU throughput at batch=32.
    _ = sess.run([out_name], {in_name: x_batches[0]})
    ort_logits_list = []
    t0 = time.perf_counter()
    for xb_np in x_batches:
        ort_logits_list.append(sess.run([out_name], {in_name: xb_np})[0])
    ort_sec = time.perf_counter() - t0
    ort_logits = np.vstack(ort_logits_list)
    ort_img_per_s = len(val_ds) / ort_sec

    pt_probs, ort_probs = softmax_np(pt_logits), softmax_np(ort_logits)
    logit_diff = np.abs(pt_logits - ort_logits)
    prob_diff = np.abs(pt_probs - ort_probs)
    pt_pred, ort_pred = pt_logits.argmax(axis=1), ort_logits.argmax(axis=1)
    mismatch_idx = np.flatnonzero(pt_pred != ort_pred)
    mismatch_names = [val_names[i] for i in mismatch_idx]

    pt_f1 = float(f1_score(y_true, pt_pred, average="macro"))
    ort_f1 = float(f1_score(y_true, ort_pred, average="macro"))
    print(f"PyTorch val macro-F1 = {pt_f1:.6f} | ONNX Runtime val macro-F1 = {ort_f1:.6f}")
    assert abs(pt_f1 - 0.950926) <= 1e-6, f"PyTorch macro-F1 {pt_f1:.6f} != 0.950926"

    # Batch size 1 vs 32 on the first 64 images using ORT CPUExecutionProvider.
    x64 = x_all[:64]
    ort_b1 = np.vstack([sess.run([out_name], {in_name: x64[i : i + 1]})[0] for i in range(64)])
    ort_b32 = np.vstack([sess.run([out_name], {in_name: x64[0:32]})[0], sess.run([out_name], {in_name: x64[32:64]})[0]])
    b1_vs_b32_max = float(np.max(np.abs(ort_b1 - ort_b32)))

    result = {
        "split": "val",
        "n_images": int(len(val_ds)),
        "onnx_file": str(args.onnx),
        "ort_providers": sess.get_providers(),
        "max_abs_logit_diff": float(np.max(logit_diff)),
        "mean_abs_logit_diff": float(np.mean(logit_diff)),
        "max_abs_prob_diff": float(np.max(prob_diff)),
        "n_class_disagreements": int(len(mismatch_idx)),
        "disagreement_images": mismatch_names,
        "pytorch_val_macro_f1": pt_f1,
        "ort_val_macro_f1": ort_f1,
        "pytorch_val_balanced_acc": float(balanced_accuracy_score(y_true, pt_pred)),
        "ort_val_balanced_acc": float(balanced_accuracy_score(y_true, ort_pred)),
        "pytorch_val_accuracy": float(accuracy_score(y_true, pt_pred)),
        "ort_val_accuracy": float(accuracy_score(y_true, ort_pred)),
        "ort_b1_vs_b32_max_abs_logit_diff_first64": b1_vs_b32_max,
        "ort_cpu_batch32_seconds": float(ort_sec),
        "ort_cpu_batch32_img_per_s_local_cpu": float(ort_img_per_s),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    md_lines = [
        "| Metric | Value |",
        "| --- | --- |",
        f"| Val images | {result['n_images']} |",
        f"| PyTorch val macro-F1 (CPU) | {pt_f1:.6f} |",
        f"| ORT val macro-F1 (CPUExecutionProvider) | {ort_f1:.6f} |",
        f"| Max abs logit diff | {result['max_abs_logit_diff']:.3e} |",
        f"| Mean abs logit diff | {result['mean_abs_logit_diff']:.3e} |",
        f"| Max abs softmax prob diff | {result['max_abs_prob_diff']:.3e} |",
        f"| Class disagreements | {result['n_class_disagreements']} |",
        f"| ORT batch=1 vs batch=32 max diff (first 64) | {b1_vs_b32_max:.3e} |",
        f"| ORT batch=32 throughput (local CPU) | {ort_img_per_s:.2f} img/s ({ort_sec:.2f} s) |",
    ]
    args.out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"Max abs logit diff: {result['max_abs_logit_diff']:.3e} | Mean: {result['mean_abs_logit_diff']:.3e}")
    print(f"Max abs prob diff:  {result['max_abs_prob_diff']:.3e}")
    print(f"Class disagreements: {result['n_class_disagreements']} ({mismatch_names})")
    print(f"ORT batch=1 vs batch=32 max abs diff (64 imgs): {b1_vs_b32_max:.3e}")
    print(f"ORT local CPU throughput (batch=32): {ort_img_per_s:.2f} img/s ({ort_sec:.2f} s over {len(val_ds)} val images)")


if __name__ == "__main__":
    main()
