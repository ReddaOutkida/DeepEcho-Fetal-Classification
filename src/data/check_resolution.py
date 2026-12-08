"""Analyze image resolutions, aspect ratios, RGBA images, and split balance."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Render headless without requiring a display server.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments with relative paths."""
    parser = argparse.ArgumentParser(description="Check resolutions, modes, and split balance.")
    parser.add_argument("--stats", type=Path, default=Path("results/eda/image_stats.csv"))
    parser.add_argument("--csv", type=Path, default=Path("data/raw/FETAL_PLANES_DB_data_no_train.csv"))
    parser.add_argument("--split-csv", type=Path, default=Path("results/split/split.csv"))
    parser.add_argument("--images-dir", type=Path, default=Path("data/raw/images"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/eda"))
    return parser.parse_args()


def load_merged_data(stats_path: Path, csv_path: Path, split_path: Path) -> pd.DataFrame:
    """Merge image stats, raw metadata, and split assignments on Image_name."""
    stats = pd.read_csv(stats_path)
    meta = pd.read_csv(csv_path, sep=";")
    meta.columns = meta.columns.str.strip()
    for col in meta.select_dtypes(include=["object", "string"]).columns:
        meta[col] = meta[col].map(lambda v: v.strip() if isinstance(v, str) else v)
    splits = pd.read_csv(split_path)[["Image_name", "split"]]

    df = stats.merge(meta[["Image_name", "Brain_plane", "Operator", "US_Machine"]], on="Image_name", how="inner")
    df = df.merge(splits, on="Image_name", how="inner")
    assert len(df) == len(stats), f"Merge row count mismatch: {len(df)} != {len(stats)}"
    df["resolution"] = df["width"].astype(str) + "x" + df["height"].astype(str)
    df["aspect_ratio"] = df["width"] / df["height"]
    return df


def save_crosstab_pair(rows: pd.Series, cols: pd.Series, order: list[str], out_dir: Path, prefix: str, label: str) -> None:
    """Compute, print, and save counts and row-normalized percentages for a crosstab."""
    ct = pd.crosstab(rows, cols).reindex(order).fillna(0).astype(int)
    pct = pd.crosstab(rows, cols, normalize="index").reindex(order).fillna(0.0) * 100.0
    ct.to_csv(out_dir / f"{prefix}_counts.csv", lineterminator="\n")
    pct.round(2).to_csv(out_dir / f"{prefix}_pct.csv", lineterminator="\n")
    print(f"{label} (counts):\n{ct.to_string()}\n")
    print(f"{label} (row %):\n{pct.round(2).to_string()}\n")


def inspect_rgba(df: pd.DataFrame, images_dir: Path, out_dir: Path) -> None:
    """Inspect all RGBA images for non-grayscale pixels and alpha bounds, and save a sample grid."""
    rgba_df = df[df["mode"] == "RGBA"].copy().reset_index(drop=True)
    records = []
    for _, row in rgba_df.iterrows():
        with Image.open(images_dir / row["rel_path"]) as img:
            arr = np.asarray(img)
        has_color = bool(np.any((arr[..., 0] != arr[..., 1]) | (arr[..., 1] != arr[..., 2])))
        records.append({
            "Image_name": row["Image_name"],
            "Plane": row["Plane"],
            "US_Machine": row["US_Machine"],
            "Operator": row["Operator"],
            "resolution": row["resolution"],
            "has_color": has_color,
            "alpha_min": int(arr[..., 3].min()),
            "alpha_max": int(arr[..., 3].max()),
            "rel_path": row["rel_path"],
        })
    res_df = pd.DataFrame(records)
    res_df.drop(columns=["rel_path"]).to_csv(out_dir / "rgba_images.csv", index=False, lineterminator="\n")
    n_colored = int(res_df["has_color"].sum())
    n_total = len(res_df)
    print(f"RGBA images ({n_total}):\n{res_df.drop(columns=['rel_path']).to_string(index=False)}\n")
    print(f"RGBA images with non-grayscale pixels (R!=G or G!=B): {n_colored} / {n_total} ({100.0 * n_colored / n_total:.2f}%)\n")

    sample = res_df.sample(n=min(12, n_total), random_state=42)
    n_cols, n_rows = 4, int(np.ceil(len(sample) / 4))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 3.3 * n_rows))
    axes_flat = np.atleast_1d(axes).ravel()
    for ax in axes_flat:
        ax.axis("off")
    for ax, (_, srow) in zip(axes_flat, sample.iterrows()):
        with Image.open(images_dir / srow["rel_path"]) as img:
            # Display original RGBA pixels directly without grayscale conversion.
            ax.imshow(np.asarray(img))
        ax.set_title(f"{srow['Image_name']}\n{srow['Plane']} | {srow['US_Machine']} | color={srow['has_color']}", fontsize=8)
    plt.suptitle(f"RGBA Sample Images (n={len(sample)} of {n_total})", fontsize=12)
    plt.tight_layout()
    fig.savefig(out_dir / "rgba_samples.png", dpi=150)
    plt.close(fig)


def inspect_splits(df: pd.DataFrame, top10_res: list[str], out_dir: Path) -> None:
    """Report mode and resolution distributions across train/val/test splits."""
    mode_ct = pd.crosstab(df["split"], df["mode"]).reindex(["train", "val", "test"])
    mode_pct = pd.crosstab(df["split"], df["mode"], normalize="index").reindex(["train", "val", "test"]) * 100.0
    mode_ct.to_csv(out_dir / "split_mode_counts.csv", lineterminator="\n")
    mode_pct.round(2).to_csv(out_dir / "split_mode_pct.csv", lineterminator="\n")
    print(f"Mode counts per split:\n{mode_ct.to_string()}\n")
    print(f"Mode row % per split:\n{mode_pct.round(2).to_string()}\n")

    res_bucket = df["resolution"].where(df["resolution"].isin(top10_res), "Other")
    res_order = top10_res + (["Other"] if (res_bucket == "Other").any() else [])
    res_ct = pd.crosstab(res_bucket, df["split"]).reindex(res_order)[["train", "val", "test"]]
    res_pct = (pd.crosstab(res_bucket, df["split"], normalize="columns") * 100.0).reindex(res_order)[["train", "val", "test"]]
    pd.crosstab(df["resolution"], df["split"])[["train", "val", "test"]].to_csv(out_dir / "split_resolution_counts.csv", lineterminator="\n")
    (pd.crosstab(df["resolution"], df["split"], normalize="columns") * 100.0)[["train", "val", "test"]].round(2).to_csv(
        out_dir / "split_resolution_pct.csv", lineterminator="\n"
    )
    print(f"Top-10 resolutions (+Other) counts per split:\n{res_ct.to_string()}\n")
    print(f"Top-10 resolutions (+Other) col % per split:\n{res_pct.round(2).to_string()}\n")


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = load_merged_data(args.stats, args.csv, args.split_csv)

    top10_res = df["resolution"].value_counts().head(10).index.tolist()
    top_df = df[df["resolution"].isin(top10_res)]
    save_crosstab_pair(top_df["resolution"], top_df["US_Machine"], top10_res, args.out_dir, "res_top10_x_us_machine", "Top-10 (width,height) x US_Machine")
    save_crosstab_pair(top_df["resolution"], top_df["Plane"], top10_res, args.out_dir, "res_top10_x_plane", "Top-10 (width,height) x Plane")

    for col, tag in [("US_Machine", "us_machine"), ("Plane", "plane")]:
        ar = df.groupby(col)["aspect_ratio"].agg(["min", "median", "max"])
        ar.round(4).to_csv(args.out_dir / f"aspect_ratio_by_{tag}.csv", lineterminator="\n")
        print(f"Aspect ratio (width/height) by {col}:\n{ar.round(4).to_string()}\n")

    inspect_rgba(df, args.images_dir, args.out_dir)
    inspect_splits(df, top10_res, args.out_dir)
    print(f"Saved resolution check outputs to {args.out_dir}")


if __name__ == "__main__":
    main()
