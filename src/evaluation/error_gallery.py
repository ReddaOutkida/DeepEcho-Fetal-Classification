"""Visualization helpers for confusion matrix and top-confidence error gallery."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def save_confusion_figure(cm_counts: np.ndarray, class_names: list[str], out_path: Path) -> None:
    """Plot and save confusion matrix annotated with counts and row percentages."""
    row_sums = cm_counts.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm_counts * 100.0, row_sums, out=np.zeros_like(cm_counts, dtype=float), where=row_sums > 0)
    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(cm_pct, cmap="Blues", vmin=0.0, vmax=100.0)
    fig.colorbar(im, ax=ax, label="Row %")
    ax.set_xticks(range(len(class_names)), class_names, rotation=30, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("Confusion Matrix (counts and row %)")
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            color = "white" if cm_pct[i, j] > 50.0 else "black"
            ax.text(j, i, f"{cm_counts[i, j]}\n({cm_pct[i, j]:.1f}%)", ha="center", va="center", color=color, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_error_gallery(
    errors_df: pd.DataFrame, cache_indices: np.ndarray, cache_path: Path, out_path: Path, n: int = 12
) -> None:
    """Save a grayscale grid of the n highest-confidence misclassifications from the .npy cache."""
    top_df = errors_df.head(n).reset_index(drop=True)
    k = len(top_df)
    cols = 3
    rows = max(1, (k + cols - 1) // cols)
    cache = np.load(cache_path, mmap_mode="r")
    fig, axes = plt.subplots(rows, cols, figsize=(16, 3.6 * rows))
    axes_flat = np.atleast_1d(axes).ravel()
    for idx, ax in enumerate(axes_flat):
        ax.axis("off")
        if idx >= k:
            continue
        row = top_df.iloc[idx]
        ax.imshow(cache[int(cache_indices[idx])], cmap="gray", vmin=0, vmax=255)
        title = f"{row['true']} -> {row['pred']} ({row['confidence']:.3f})\n{row['US_Machine']} | {row['resolution']} | {row['Image_name']}"
        ax.set_title(title, fontsize=8)
    fig.suptitle(f"Top {k} Most Confident Errors", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
