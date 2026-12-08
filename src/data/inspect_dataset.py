"""CLI dataset inspection and exploratory analysis for FETAL_PLANES_DB."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Render headless so figures save cleanly without a display server.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments using relative defaults for portability."""
    parser = argparse.ArgumentParser(description="Inspect FETAL_PLANES_DB dataset.")
    parser.add_argument("--csv", type=Path, default=Path("data/raw/FETAL_PLANES_DB_data_no_train.csv"))
    parser.add_argument("--images-dir", type=Path, default=Path("data/raw/images"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/eda"))
    return parser.parse_args()


def load_csv(csv_path: Path) -> pd.DataFrame:
    """Load semicolon-delimited metadata and strip whitespace from headers and strings."""
    df = pd.read_csv(csv_path, sep=";")
    df.columns = df.columns.str.strip()
    for col in df.select_dtypes(include=["object", "string"]).columns:
        # Preserve NaNs while stripping stray whitespace from string fields.
        df[col] = df[col].map(lambda v: v.strip() if isinstance(v, str) else v)
    return df


def analyze_metadata(df: pd.DataFrame, out_dir: Path) -> dict:
    """Compute, print, and save metadata distributions, patient stats, and crosstabs."""
    missing = df.isna().sum()
    dup_images = int(df["Image_name"].duplicated().sum())
    print(f"CSV shape: {df.shape}\nDtypes:\n{df.dtypes}\n")
    print(f"Missing values:\n{missing}\n\nDuplicate Image_name count: {dup_images}\n")

    meta_counts = {}
    for col in ["Plane", "Brain_plane", "Operator", "US_Machine"]:
        vc = df[col].value_counts(dropna=False)
        meta_counts[col] = {str(k): int(v) for k, v in vc.items()}
        print(f"Value counts [{col}]:\n{vc}\n")

    unique_patients = int(df["Patient_num"].nunique(dropna=True))
    imgs_per_patient = df.groupby("Patient_num").size()
    ipp_desc = {k: float(v) for k, v in imgs_per_patient.describe().items()}
    ipp_desc["max"] = float(imgs_per_patient.max())
    planes_per_patient = df.groupby("Patient_num")["Plane"].nunique().value_counts().sort_index()
    multi_machine_patients = int((df.groupby("Patient_num")["US_Machine"].nunique() > 1).sum())

    print(f"Unique patients: {unique_patients}")
    print(f"Images per patient:\n{pd.Series(ipp_desc)}\n")
    print(f"Distinct Plane classes per patient:\n{planes_per_patient}\n")
    print(f"Patients with >1 US_Machine: {multi_machine_patients}\n")
    pd.Series(ipp_desc, name="value").to_csv(out_dir / "images_per_patient_stats.csv")
    planes_per_patient.rename("patient_count").to_csv(out_dir / "distinct_planes_per_patient.csv")

    crosstabs = {}
    for col, tag in [("US_Machine", "us_machine"), ("Operator", "operator")]:
        counts = pd.crosstab(df["Plane"], df[col])
        pct = pd.crosstab(df["Plane"], df[col], normalize="index") * 100.0
        counts.to_csv(out_dir / f"crosstab_plane_{tag}_counts.csv")
        pct.round(2).to_csv(out_dir / f"crosstab_plane_{tag}_pct.csv")
        print(f"Crosstab Plane x {col} (counts):\n{counts}\n")
        print(f"Crosstab Plane x {col} (row %):\n{pct.round(2)}\n")
        crosstabs[col] = {
            "counts": counts.to_dict(),
            "row_pct": pct.round(4).to_dict(),
        }

    return {
        "csv_shape": list(df.shape),
        "dtypes": {col: str(dt) for col, dt in df.dtypes.items()},
        "missing_values": {col: int(v) for col, v in missing.items()},
        "duplicate_image_names": dup_images,
        "unique_patients": unique_patients,
        "value_counts": meta_counts,
        "images_per_patient": ipp_desc,
        "distinct_planes_per_patient": {int(k): int(v) for k, v in planes_per_patient.items()},
        "patients_with_multiple_us_machines": multi_machine_patients,
        "crosstabs": crosstabs,
    }


def match_images(df: pd.DataFrame, images_dir: Path) -> tuple[list[tuple[int, Path]], dict]:
    """Recursively match CSV Image_name entries to files without assuming folder layout or extension."""
    all_files = sorted(p for p in images_dir.rglob("*") if p.is_file())
    ext_counts = Counter(p.suffix.lower() or "<no_ext>" for p in all_files)
    subfolder_counts = Counter(str(p.parent.relative_to(images_dir)) for p in all_files)

    stem_to_paths: dict[str, list[Path]] = defaultdict(list)
    for p in all_files:
        stem_to_paths[p.stem].append(p)

    matched_rows, missing_csv, ambiguous_csv = [], [], []
    for idx, img_name in df["Image_name"].items():
        hits = stem_to_paths.get(str(img_name), [])
        if len(hits) == 1:
            matched_rows.append((idx, hits[0]))
        elif len(hits) > 1:
            ambiguous_csv.append(str(img_name))
        else:
            missing_csv.append(str(img_name))

    csv_names = set(df["Image_name"].astype(str))
    orphan_files = [str(p.relative_to(images_dir)) for p in all_files if p.stem not in csv_names]

    print(f"Detected extensions: {dict(ext_counts)}")
    print(f"Detected image subfolders: {dict(subfolder_counts)}")
    print(f"Matched CSV rows: {len(matched_rows)} / {len(df)}")
    print(f"Ambiguous CSV matches: {len(ambiguous_csv)} (examples: {ambiguous_csv[:10]})")
    print(f"CSV rows missing image file: {len(missing_csv)} (examples: {missing_csv[:10]})")
    print(f"Image files with no CSV row: {len(orphan_files)} (examples: {orphan_files[:10]})\n")

    return matched_rows, {
        "total_files_found": len(all_files),
        "detected_extensions": dict(ext_counts),
        "detected_subfolders": dict(subfolder_counts),
        "matched_rows": len(matched_rows),
        "ambiguous_matches_count": len(ambiguous_csv),
        "ambiguous_matches_examples": ambiguous_csv[:10],
        "missing_image_rows_count": len(missing_csv),
        "missing_image_rows_examples": missing_csv[:10],
        "orphan_image_files_count": len(orphan_files),
        "orphan_image_files_examples": orphan_files[:10],
    }


def inspect_images(df: pd.DataFrame, matched_rows: list[tuple[int, Path]], images_dir: Path, out_dir: Path) -> tuple[pd.DataFrame, dict]:
    """Read image headers for dimensions/mode, then verify file integrity across all matched images."""
    records = []
    for idx, path in tqdm(matched_rows, desc="Inspecting images"):
        width = height = None
        mode = error = ""
        corrupted = False
        try:
            # PIL Image.open parses header metadata lazily without decoding pixel buffers.
            with Image.open(path) as img:
                width, height = img.size
                mode = img.mode
        except Exception as exc:
            corrupted, error = True, f"header_error: {exc}"
        if not corrupted:
            try:
                # verify() must run on a fresh handle because it consumes/invalidates the stream.
                with Image.open(path) as img:
                    img.verify()
            except Exception as exc:
                corrupted, error = True, f"verify_error: {exc}"

        records.append({
            "Image_name": df.at[idx, "Image_name"],
            "Patient_num": df.at[idx, "Patient_num"],
            "Plane": df.at[idx, "Plane"],
            "rel_path": str(path.relative_to(images_dir)),
            "abs_path": str(path),
            "extension": path.suffix.lower(),
            "width": width,
            "height": height,
            "mode": mode,
            "is_corrupted": corrupted,
            "error": error,
        })

    stats_df = pd.DataFrame(records)
    stats_df.drop(columns=["abs_path"]).to_csv(out_dir / "image_stats.csv", index=False)

    valid = stats_df[~stats_df["is_corrupted"]]
    corrupted_count = int(stats_df["is_corrupted"].sum())
    mode_counts = {str(k): int(v) for k, v in valid["mode"].value_counts().items()}
    res_counts = valid.groupby(["width", "height"]).size().sort_values(ascending=False)
    top_10_res = [{"width": int(w), "height": int(h), "count": int(c)} for (w, h), c in res_counts.head(10).items()]
    w_stats = {"min": int(valid["width"].min()), "median": float(valid["width"].median()), "max": int(valid["width"].max())}
    h_stats = {"min": int(valid["height"].min()), "median": float(valid["height"].median()), "max": int(valid["height"].max())}

    print(f"Corrupted images: {corrupted_count}")
    print(f"Width (min/median/max): {w_stats}")
    print(f"Height (min/median/max): {h_stats}")
    print(f"Mode counts: {mode_counts}")
    print(f"Distinct (width, height) pairs: {len(res_counts)}")
    print(f"Top 10 resolutions:\n{res_counts.head(10)}\n")

    return stats_df, {
        "inspected_count": len(stats_df),
        "corrupted_count": corrupted_count,
        "width": w_stats,
        "height": h_stats,
        "mode_counts": mode_counts,
        "distinct_resolutions_count": int(len(res_counts)),
        "top_10_resolutions": top_10_res,
    }


def save_figures(df: pd.DataFrame, stats_df: pd.DataFrame, out_dir: Path) -> None:
    """Generate and save EDA plots plus a seeded sample grid per class."""
    fig, ax = plt.subplots(figsize=(8, 5))
    counts = df["Plane"].value_counts()
    counts.plot(kind="bar", ax=ax, color="steelblue")
    ax.set_title("Class Distribution (Plane)")
    ax.set_ylabel("Image Count")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    fig.savefig(out_dir / "class_distribution.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    pd.crosstab(df["Plane"], df["US_Machine"]).plot(kind="bar", stacked=True, ax=ax)
    ax.set_title("Plane x US_Machine Distribution")
    ax.set_ylabel("Image Count")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    fig.savefig(out_dir / "plane_by_us_machine.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ipp = df.groupby("Patient_num").size()
    ax.hist(ipp, bins=30, color="teal", edgecolor="white")
    ax.set_title("Images per Patient Distribution")
    ax.set_xlabel("Images per Patient")
    ax.set_ylabel("Number of Patients")
    plt.tight_layout()
    fig.savefig(out_dir / "images_per_patient_hist.png", dpi=150)
    plt.close(fig)

    valid = stats_df[~stats_df["is_corrupted"]]
    classes = sorted(valid["Plane"].dropna().unique())
    n_samples = 6
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(len(classes), n_samples, figsize=(15, 2.5 * len(classes)))
    for row_idx, cls in enumerate(classes):
        cls_df = valid[valid["Plane"] == cls]
        chosen = rng.choice(cls_df.index.to_numpy(), size=min(n_samples, len(cls_df)), replace=False)
        for col_idx in range(n_samples):
            ax = axes[row_idx, col_idx] if len(classes) > 1 else axes[col_idx]
            ax.axis("off")
            if col_idx < len(chosen):
                with Image.open(cls_df.loc[chosen[col_idx], "abs_path"]) as img:
                    arr = np.asarray(img)
                ax.imshow(arr, cmap="gray" if arr.ndim == 2 else None)
                if col_idx == 0:
                    ax.set_title(cls, loc="left", fontsize=10, fontweight="bold")
    plt.suptitle("Random Sample Images per Class (seed=42)", fontsize=13)
    plt.tight_layout()
    fig.savefig(out_dir / "sample_grid.png", dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = load_csv(args.csv)
    meta_summary = analyze_metadata(df, args.out_dir)
    matched_rows, match_summary = match_images(df, args.images_dir)
    stats_df, img_summary = inspect_images(df, matched_rows, args.images_dir, args.out_dir)
    save_figures(df, stats_df, args.out_dir)
    summary = {"metadata": meta_summary, "matching": match_summary, "images": img_summary}
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved EDA outputs to {args.out_dir}")


if __name__ == "__main__":
    main()
