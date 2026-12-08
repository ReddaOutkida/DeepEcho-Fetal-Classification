"""Verify cached dataset integrity, class weights, DataLoader throughput, and augmentations."""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # Allow direct script execution.

import matplotlib

matplotlib.use("Agg")  # Render headless without requiring a display server.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.build_cache import resize_image_for_cache
from src.data.dataset import (
    CLASSES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    FetalPlanesDataset,
    make_generator,
    seed_worker,
)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments with relative defaults."""
    p = argparse.ArgumentParser(description="Sanity-check cached dataset and transforms.")
    p.add_argument("--split-csv", type=Path, default=Path("results/split/split.csv"))
    p.add_argument("--balance-csv", type=Path, default=Path("results/split/split_class_balance.csv"))
    p.add_argument("--cache-path", type=Path, default=Path("data/processed/cache_240x336.npy"))
    p.add_argument("--images-dir", type=Path, default=Path("data/raw/images"))
    p.add_argument("--weights-out", type=Path, default=Path("results/split/class_weights.json"))
    p.add_argument("--fig-out", type=Path, default=Path("results/eda/aug_samples.png"))
    p.add_argument("--report-out", type=Path, default=Path("results/eda/sanity_check_dataset.json"))
    return p.parse_args()


def denormalize(tensor: torch.Tensor) -> np.ndarray:
    """Undo ImageNet normalization for visualization as HxWxC float image in [0, 1]."""
    mean = torch.tensor(IMAGENET_MEAN, dtype=tensor.dtype).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=tensor.dtype).view(3, 1, 1)
    return (tensor * std + mean).clamp(0.0, 1.0).permute(1, 2, 0).numpy()


def main() -> None:
    args = parse_args()
    torch.manual_seed(42)

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    print(f"torch: {torch.__version__} | torchvision: {__import__('torchvision').__version__}")
    print(f"cuda_available: {torch.cuda.is_available()} | gpu: {gpu_name}\n")

    balance_df = pd.read_csv(args.balance_csv)
    datasets = {
        "train": FetalPlanesDataset("train", args.split_csv, args.cache_path, train=True),
        "val": FetalPlanesDataset("val", args.split_csv, args.cache_path, train=False),
        "test": FetalPlanesDataset("test", args.split_csv, args.cache_path, train=False),
    }

    lengths = {sp: len(ds) for sp, ds in datasets.items()}
    assert lengths == {"train": 8879, "val": 1845, "test": 1676}, f"Unexpected lengths: {lengths}"
    print(f"Dataset lengths: {lengths}")

    label_counts = {}
    for sp, ds in datasets.items():
        counts = np.bincount(ds.labels, minlength=len(CLASSES)).tolist()
        label_counts[sp] = {CLASSES[i]: int(counts[i]) for i in range(len(CLASSES))}
        ref = balance_df[balance_df["split"] == sp].set_index("Plane")["images"].to_dict()
        assert label_counts[sp] == {k: int(v) for k, v in ref.items()}, f"Count mismatch in {sp}"
        print(f"Label counts [{sp}]: {label_counts[sp]}")

    # Inverse-frequency class weights from TRAIN ONLY, normalized so mean(weights) == 1.0.
    train_counts = np.array([label_counts["train"][c] for c in CLASSES], dtype=np.float64)
    raw_w = 1.0 / train_counts
    norm_w = raw_w / raw_w.mean()
    weights_dict = {CLASSES[i]: round(float(norm_w[i]), 6) for i in range(len(CLASSES))}
    args.weights_out.parent.mkdir(parents=True, exist_ok=True)
    args.weights_out.write_text(json.dumps({"classes": CLASSES, "weights": weights_dict, "mean": float(norm_w.mean())}, indent=2), encoding="utf-8")
    print(f"\nTrain class weights (mean={norm_w.mean():.4f}): {weights_dict}\n")

    # Verify cache exactness against raw PNG decoding on 20 random images (seed 42).
    split_df = pd.read_csv(args.split_csv)
    cache_mm = np.load(args.cache_path, mmap_mode="r")
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(split_df), size=20, replace=False)
    max_diff = 0
    for idx in sample_idx:
        rebuilt, _ = resize_image_for_cache(args.images_dir / f"{split_df.at[idx, 'Image_name']}.png")
        diff = int(np.max(np.abs(cache_mm[idx].astype(np.int16) - rebuilt.astype(np.int16))))
        max_diff = max(max_diff, diff)
    assert max_diff == 0, f"Cache mismatch detected: max_abs_diff={max_diff}"
    print(f"Cache-vs-PNG check on 20 random images (seed=42): max_abs_diff = {max_diff}")

    # Smoke test DataLoader (batch_size=32, num_workers=2) and batch stats.
    train_loader = DataLoader(
        datasets["train"], batch_size=32, shuffle=True, num_workers=2,
        worker_init_fn=seed_worker, generator=make_generator(42),
    )
    eval_loader = DataLoader(datasets["val"], batch_size=32, shuffle=False, num_workers=0)

    x_tr, _ = next(iter(train_loader))
    x_ev, _ = next(iter(eval_loader))
    tr_stats = {"shape": list(x_tr.shape), "dtype": str(x_tr.dtype), "min": float(x_tr.min()), "max": float(x_tr.max()), "mean": float(x_tr.mean()), "std": float(x_tr.std())}
    ev_stats = {"shape": list(x_ev.shape), "dtype": str(x_ev.dtype), "min": float(x_ev.min()), "max": float(x_ev.max()), "mean": float(x_ev.mean()), "std": float(x_ev.std())}
    print(f"Train batch stats: {tr_stats}")
    print(f"Eval batch stats:  {ev_stats}")

    t0 = time.perf_counter()
    n_imgs = 0
    for b_idx, (xb, _) in enumerate(train_loader):
        n_imgs += xb.size(0)
        if b_idx == 9:
            break
    elapsed = time.perf_counter() - t0
    imgs_per_sec = n_imgs / elapsed
    print(f"Local DataLoader throughput (10 batches, num_workers=2, local CPU measure, not Kaggle): {imgs_per_sec:.1f} img/s ({n_imgs} imgs in {elapsed:.2f}s)")

    # Save 6x4 augmentation sample grid (col 0 = eval, cols 1..3 = train augs).
    eval_train_ds = FetalPlanesDataset("train", args.split_csv, args.cache_path, train=False)
    fig, axes = plt.subplots(len(CLASSES), 4, figsize=(13, 2.4 * len(CLASSES)))
    for r_idx, cls_name in enumerate(CLASSES):
        pos = int(rng.choice([i for i, y in enumerate(datasets["train"].labels) if y == r_idx]))
        imgs = [eval_train_ds[pos][0]] + [datasets["train"][pos][0] for _ in range(3)]
        titles = [f"{cls_name}\n(eval)", "train aug 1", "train aug 2", "train aug 3"]
        for c_idx in range(4):
            ax = axes[r_idx, c_idx]
            ax.imshow(denormalize(imgs[c_idx]))
            ax.set_title(titles[c_idx], fontsize=9)
            ax.axis("off")
    plt.suptitle("FetalPlanesDataset Augmentation Sanity Check (seed=42)", fontsize=12)
    plt.tight_layout()
    args.fig_out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.fig_out, dpi=150)
    plt.close(fig)

    summary = {
        "torch": torch.__version__,
        "torchvision": __import__("torchvision").__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": gpu_name,
        "lengths": lengths,
        "label_counts": label_counts,
        "class_weights": weights_dict,
        "cache_max_abs_diff": max_diff,
        "train_batch": tr_stats,
        "eval_batch": ev_stats,
        "local_throughput_img_s": round(imgs_per_sec, 2),
    }
    args.report_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved aug grid to {args.fig_out} and report to {args.report_out}")


if __name__ == "__main__":
    main()
