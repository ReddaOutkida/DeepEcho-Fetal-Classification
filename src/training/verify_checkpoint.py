"""Verify checkpoint save/load reproducibility against logged best validation macro-F1."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # Allow direct script execution.

import torch
from torch.utils.data import DataLoader, Subset

from src.data.dataset import CLASSES, FetalPlanesDataset
from src.evaluation.metrics import compute_metrics
from src.models.factory import build_model
from src.training.train import make_stratified_subset_indices


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for checkpoint verification."""
    p = argparse.ArgumentParser(description="Verify saved checkpoint reproduces logged val macro-F1.")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--run-name", required=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = json.loads((Path("results/runs") / args.run_name / "config.json").read_text(encoding="utf-8"))
    run_args = cfg["args"]
    logged_f1 = float(cfg["best_val_metrics"]["macro_f1"])

    val_base = FetalPlanesDataset("val", run_args["split_csv"], run_args["cache_path"], train=False)
    subset_n = run_args.get("subset")
    val_ds = (
        Subset(val_base, make_stratified_subset_indices(val_base.labels, int(subset_n) // 2, int(run_args["seed"])))
        if subset_n is not None
        else val_base
    )
    loader = DataLoader(val_ds, batch_size=int(run_args["batch_size"]), shuffle=False, num_workers=0)

    model = build_model(run_args["model"], num_classes=len(CLASSES), pretrained=False)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    y_true, y_pred = [], []
    with torch.no_grad():
        for xb, yb in loader:
            y_true.extend(yb.tolist())
            y_pred.extend(model(xb).argmax(dim=1).tolist())

    metrics = compute_metrics(y_true, y_pred, CLASSES)
    diff = abs(metrics["macro_f1"] - logged_f1)
    print(f"Run: {args.run_name} | Logged val macro_f1={logged_f1:.6f} | Recomputed={metrics['macro_f1']:.6f} | diff={diff:.2e}")
    assert diff <= 1e-6, f"Checkpoint verification failed: diff={diff} > 1e-6"
    print("Checkpoint verification PASSED (diff <= 1e-6).")


if __name__ == "__main__":
    main()
