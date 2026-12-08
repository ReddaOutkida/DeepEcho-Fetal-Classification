"""Plot training/validation loss and macro-F1/accuracy curves for a run."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Render headless without requiring a display server.
import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot run loss and F1/accuracy curves.")
    parser.add_argument("--run-name", required=True)
    args = parser.parse_args()

    run_dir = Path("results/runs") / args.run_name
    df = pd.read_csv(run_dir / "epochs.csv")
    best_row = df.loc[df["val_macro_f1"].idxmax()]
    best_ep = int(best_row["epoch"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.plot(df["epoch"], df["train_loss"], marker="o", label="train_loss")
    ax1.plot(df["epoch"], df["val_loss"], marker="s", label="val_loss")
    ax1.axvline(best_ep, color="gray", linestyle="--", label=f"best_epoch={best_ep}")
    ax1.set_title(f"{args.run_name} - Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(df["epoch"], df["val_macro_f1"], marker="o", label="val_macro_f1")
    ax2.plot(df["epoch"], df["train_acc"], marker="s", label="train_acc")
    ax2.axvline(best_ep, color="gray", linestyle="--", label=f"best_epoch={best_ep} ({best_row['val_macro_f1']:.4f})")
    ax2.set_title(f"{args.run_name} - F1 & Train Acc")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Score")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    out_path = run_dir / "curves.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
