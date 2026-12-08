"""Aggregate validation metrics and runtime statistics across all non-smoke training runs."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from src.data.dataset import CLASSES


def load_run_row(run_dir: Path) -> dict:
    """Extract summary fields from config.json and epochs.csv for a single run."""
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    df = pd.read_csv(run_dir / "epochs.csv")
    args = cfg["args"]
    bm = cfg["best_val_metrics"]
    epochs_run = int(len(df))
    last5 = df["val_macro_f1"].tail(5)
    img_s_tail = df.loc[df["epoch"] >= 2, "train_img_per_s"]
    mean_img_s = float(img_s_tail.mean()) if len(img_s_tail) > 0 else float(df["train_img_per_s"].mean())

    row = {
        "run_name": run_dir.name,
        "model": args["model"],
        "class_weights": bool(args["class_weights"]),
        "hflip": bool(args["hflip"]),
        "no_aug": bool(args["no_aug"]),
        "seed": int(args["seed"]),
        "epochs_run": epochs_run,
        "early_stopped": epochs_run < int(args["epochs"]),
        "best_epoch": int(cfg["best_epoch"]),
        "val_macro_f1_best": float(bm["macro_f1"]),
        "val_macro_f1_last": float(df["val_macro_f1"].iloc[-1]),
        "val_macro_f1_last5_mean": float(last5.mean()),
        "val_macro_f1_last5_min": float(last5.min()),
        "val_macro_f1_last5_max": float(last5.max()),
        "val_balanced_acc": float(bm["balanced_accuracy"]),
    }
    for cls in CLASSES:
        row[f"recall_{cls.replace(' ', '_')}"] = float(bm["per_class"][cls]["recall"])
    row["mean_epoch_seconds"] = float(df["epoch_seconds"].mean())
    row["mean_train_img_per_s_ep2_end"] = mean_img_s
    row["total_training_minutes"] = float(cfg["total_training_seconds"]) / 60.0
    row["trainable_params"] = int(cfg["param_counts"]["trainable"])
    return row


def format_markdown_table(df: pd.DataFrame) -> str:
    """Format DataFrame as a plain Markdown pipe table."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, r in df.iterrows():
        vals = [f"{v:.6f}" if isinstance(v, float) and abs(v) < 10 and "minutes" not in c and "seconds" not in c and "img_per_s" not in c
                else (f"{v:.2f}" if isinstance(v, float) else str(v))
                for c, v in zip(cols, r.tolist())]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    runs_root = Path("results/runs")
    run_dirs = sorted(
        d for d in runs_root.iterdir()
        if d.is_dir() and not d.name.startswith(("smoke", "gpu_smoke")) and (d / "config.json").exists()
    )
    summary_df = pd.DataFrame([load_run_row(d) for d in run_dirs])

    out_dir = Path("results/comparison")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_dir / "runs_val_summary.csv", index=False)
    (out_dir / "runs_val_summary.md").write_text(format_markdown_table(summary_df), encoding="utf-8")

    print("=== Validation Summary Across Runs ===")
    print(summary_df.to_string(index=False))

    seed_mask = (
        (summary_df["model"] == "efficientnet_b0")
        & (summary_df["class_weights"])
        & (~summary_df["hflip"])
        & (~summary_df["no_aug"])
    )
    seeds_df = summary_df[seed_mask]
    if len(seeds_df) >= 2:
        best_vals = seeds_df["val_macro_f1_best"].to_numpy()
        last_vals = seeds_df["val_macro_f1_last"].to_numpy()
        m_best, std_best = float(np.mean(best_vals)), float(np.std(best_vals, ddof=1))
        r_best = float(np.max(best_vals) - np.min(best_vals))
        m_last, std_last = float(np.mean(last_vals)), float(np.std(last_vals, ddof=1))
        r_last = float(np.max(last_vals) - np.min(last_vals))
        thresh = m_best + r_best

        print("\n=== EfficientNet-B0 + CW Seed Repeats ===")
        print(f"best_epoch val_macro_f1: mean={m_best:.6f}, std={std_best:.6f}, range={r_best:.6f} ([{np.min(best_vals):.6f}, {np.max(best_vals):.6f}])")
        print(f"last_epoch val_macro_f1: mean={m_last:.6f}, std={std_last:.6f}, range={r_last:.6f} ([{np.min(last_vals):.6f}, {np.max(last_vals):.6f}])")
        print(f"Threshold (M + R): {m_best:.6f} + {r_best:.6f} = {thresh:.6f}")

        print("\n=== Threshold Check for Non-Baseline Runs ===")
        for _, row in summary_df[~seed_mask].iterrows():
            diff = float(row["val_macro_f1_best"]) - thresh
            exceeds = "yes" if diff > 0 else "no"
            print(f"  {row['run_name']}: val_macro_f1_best={row['val_macro_f1_best']:.6f} | exceeds M+R={exceeds} | diff={diff:+.6f}")


if __name__ == "__main__":
    main()
