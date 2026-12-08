"""Run step-3 shortcut and leakage diagnostics (Q1-Q7) on split and image files."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments with relative defaults."""
    p = argparse.ArgumentParser(description="Run split and shortcut diagnostics (Q1-Q7).")
    p.add_argument("--split-csv", type=Path, default=Path("results/split/split.csv"))
    p.add_argument("--stats", type=Path, default=Path("results/eda/image_stats.csv"))
    p.add_argument("--rgba-csv", type=Path, default=Path("results/eda/rgba_images.csv"))
    p.add_argument("--images-dir", type=Path, default=Path("data/raw/images"))
    p.add_argument("--hashes-csv", type=Path, default=Path("results/eda/image_hashes.csv"))
    p.add_argument("--out-dir", type=Path, default=Path("results/split/diagnostics"))
    return p.parse_args()


def load_data(split_csv: Path, stats_csv: Path) -> pd.DataFrame:
    """Merge split metadata with image dimensions/mode on Image_name."""
    splits = pd.read_csv(split_csv)  # Written by make_split.py as comma-separated LF CSV.
    stats = pd.read_csv(stats_csv)[["Image_name", "rel_path", "width", "height", "mode"]]
    df = splits.merge(stats, on="Image_name", how="inner")
    assert len(df) == len(splits), f"Row mismatch: {len(df)} != {len(splits)}"
    df["resolution"] = df["width"].astype(str) + "x" + df["height"].astype(str)
    df["aspect_ratio"] = df["width"] / df["height"]
    return df


def analyze_hashes_and_uniformity(df: pd.DataFrame, images_dir: Path, hashes_csv: Path, out_dir: Path) -> dict:
    """Compute file SHA-256 hashes (Q1) and dark-gray pixel uniformity heuristic (Q7)."""
    hashes, modal_fracs, modal_vals, stds = [], [], [], []
    for rel in tqdm(df["rel_path"], desc="Hashing & checking uniformity"):
        path = images_dir / rel
        hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
        with Image.open(path) as img:
            arr = np.asarray(img.convert("L"), dtype=np.uint8)
        counts = np.bincount(arr.ravel(), minlength=256)
        m_val = int(counts.argmax())
        modal_vals.append(m_val)
        modal_fracs.append(float(counts[m_val] / arr.size))
        stds.append(float(arr.std()))

    df["sha256"] = hashes
    df["modal_val"] = modal_vals
    df["modal_frac"] = modal_fracs
    df["pixel_std"] = stds
    hashes_csv.parent.mkdir(parents=True, exist_ok=True)
    df[["Image_name", "sha256"]].to_csv(hashes_csv, index=False, lineterminator="\n")

    grp = df.groupby("sha256").agg(
        count=("Image_name", "size"),
        n_splits=("split", "nunique"),
        n_planes=("Plane", "nunique"),
        n_patients=("Patient_num", "nunique"),
        names=("Image_name", lambda s: list(s)[:4]),
        splits=("split", lambda s: sorted(set(s))),
        planes=("Plane", lambda s: sorted(set(s))),
        patients=("Patient_num", lambda s: sorted(set(s))),
    )
    dups = grp[grp["count"] > 1]
    cross_split = dups[dups["n_splits"] > 1]
    conflict_plane = dups[dups["n_planes"] > 1]
    single_patient = dups[dups["n_patients"] == 1]

    q1 = {
        "distinct_hashes": int(len(grp)),
        "duplicate_groups_gt1": int(len(dups)),
        "duplicate_images_in_groups": int(dups["count"].sum()),
        "cross_split_groups": int(len(cross_split)),
        "cross_split_examples": cross_split.head(10).reset_index().to_dict(orient="records"),
        "conflicting_plane_groups": int(len(conflict_plane)),
        "conflicting_plane_examples": conflict_plane.head(10).reset_index().to_dict(orient="records"),
        "single_patient_groups": int(len(single_patient)),
        "single_patient_examples": single_patient.head(10).reset_index().to_dict(orient="records"),
    }
    dups.reset_index().to_csv(out_dir / "q1_duplicate_hash_groups.csv", index=False, lineterminator="\n")
    print(f"Q1 - Distinct hashes: {q1['distinct_hashes']}, dup groups (>1): {q1['duplicate_groups_gt1']} ({q1['duplicate_images_in_groups']} imgs)")
    print(f"     Cross-split groups: {q1['cross_split_groups']} | Conflicting Plane: {q1['conflicting_plane_groups']} | Single-patient: {q1['single_patient_groups']}")
    for tag, sub in [("cross_split", cross_split), ("conflict_plane", conflict_plane), ("single_patient", single_patient)]:
        if not sub.empty:
            print(f"     Examples [{tag}]:\n{sub.head(10)[['count', 'splits', 'planes', 'patients', 'names']].to_string()}")

    # Q7: Heuristic for measurement-table screenshots (mostly uniform dark-gray background).
    table_like = df[(df["modal_frac"] >= 0.70) & (df["modal_val"].between(20, 70)) & (df["pixel_std"] <= 30.0)]
    q7 = {
        "threshold": "modal_frac >= 0.70 AND 20 <= modal_val <= 70 AND pixel_std <= 30.0",
        "flagged_count": int(len(table_like)),
        "flagged_pct": round(100.0 * len(table_like) / len(df), 4),
        "flagged_by_plane": table_like["Plane"].value_counts().to_dict(),
        "flagged_by_machine": table_like["US_Machine"].value_counts().to_dict(),
        "flagged_rgba_count": int((table_like["mode"] == "RGBA").sum()),
    }
    table_like[["Image_name", "split", "Plane", "US_Machine", "mode", "modal_val", "modal_frac", "pixel_std"]].to_csv(
        out_dir / "q7_uniform_dark_gray_candidates.csv", index=False, lineterminator="\n"
    )
    print(f"\nQ7 - Uniform dark-gray candidates ({q7['threshold']}): {q7['flagged_count']} / {len(df)} ({q7['flagged_pct']}%)")
    print(f"     By Plane: {q7['flagged_by_plane']} | By US_Machine: {q7['flagged_by_machine']} | RGBA: {q7['flagged_rgba_count']}\n")
    return {"q1": q1, "q7": q7}


def run_split_checks(df: pd.DataFrame, out_dir: Path) -> dict:
    """Compute and print Q2-Q6 diagnostics from split and image metadata."""
    # Q2: Resolutions absent from at least one split.
    img_ct = pd.crosstab(df["resolution"], df["split"]).reindex(columns=["train", "val", "test"], fill_value=0)
    pat_ct = df.groupby(["resolution", "split"])["Patient_num"].nunique().unstack(fill_value=0).reindex(columns=["train", "val", "test"], fill_value=0)
    absent = img_ct[(img_ct == 0).any(axis=1)].copy()
    absent["total"] = absent.sum(axis=1)
    absent = absent.join(pat_ct, rsuffix="_patients").sort_values("total", ascending=False)
    absent.to_csv(out_dir / "q2_absent_resolutions.csv", lineterminator="\n")
    print(f"Q2 - Resolutions absent from >=1 split ({len(absent)} total; top 20):\n{absent.head(20).to_string()}\n")

    # Q3: 692x480 group.
    g692 = df[df["resolution"] == "692x480"]
    q3 = {
        "total_images": int(len(g692)),
        "total_patients": int(g692["Patient_num"].nunique()),
        "per_split": g692.groupby("split").agg(images=("Image_name", "size"), patients=("Patient_num", "nunique")).to_dict(orient="index"),
        "by_plane": g692.groupby("Plane").agg(images=("Image_name", "size"), patients=("Patient_num", "nunique")).to_dict(orient="index"),
        "by_machine": g692.groupby("US_Machine").agg(images=("Image_name", "size"), patients=("Patient_num", "nunique")).to_dict(orient="index"),
    }
    print(f"Q3 - 692x480 summary:\n{json.dumps(q3, indent=2)}\n")

    # Q4: Top 10 patients + patients > 40 images per split.
    pat_grp = df.groupby(["Patient_num", "split"]).agg(images=("Image_name", "size"), classes=("Plane", lambda s: s.value_counts().to_dict())).reset_index()
    top10_pat = pat_grp.sort_values("images", ascending=False).head(10)
    top10_pat.to_csv(out_dir / "q4_top10_patients.csv", index=False, lineterminator="\n")
    gt40_rows = []
    for sp in ["train", "val", "test"]:
        sp_pats = pat_grp[pat_grp["split"] == sp]
        big = sp_pats[sp_pats["images"] > 40]
        sp_total = int(sp_pats["images"].sum())
        gt40_rows.append({"split": sp, "patients_gt40": int(len(big)), "images_in_gt40": int(big["images"].sum()), "pct_of_split": round(100.0 * big["images"].sum() / sp_total, 2)})
    gt40_df = pd.DataFrame(gt40_rows)
    gt40_df.to_csv(out_dir / "q4_patients_gt40_per_split.csv", index=False, lineterminator="\n")
    print(f"Q4 - Top 10 patients:\n{top10_pat.to_string(index=False)}\n\nPatients >40 images per split:\n{gt40_df.to_string(index=False)}\n")

    # Q5: Portrait (aspect_ratio < 1) and 5 largest aspect ratios.
    portrait = df[df["aspect_ratio"] < 1.0][["Image_name", "split", "Plane", "US_Machine", "resolution", "aspect_ratio"]]
    largest5 = df.nlargest(5, "aspect_ratio")[["Image_name", "split", "Plane", "US_Machine", "resolution", "aspect_ratio"]]
    portrait.to_csv(out_dir / "q5_portrait_images.csv", index=False, lineterminator="\n")
    largest5.to_csv(out_dir / "q5_largest5_aspect_ratios.csv", index=False, lineterminator="\n")
    print(f"Q5 - Portrait (aspect_ratio < 1) count: {len(portrait)} (up to 20):\n{portrait.head(20).to_string(index=False)}\n")
    print(f"Q5 - 5 largest aspect ratios:\n{largest5.to_string(index=False)}\n")

    # Q6: RGBA share per split, class, machine.
    rgba = df[df["mode"] == "RGBA"]
    sp_tot = df["split"].value_counts()
    q6_split = pd.DataFrame({"rgba_count": rgba["split"].value_counts(), "split_total": sp_tot}).reindex(["train", "val", "test"]).fillna(0).astype(int)
    q6_split["pct_of_split"] = (100.0 * q6_split["rgba_count"] / q6_split["split_total"]).round(4)
    q6_split.to_csv(out_dir / "q6_rgba_by_split.csv", lineterminator="\n")
    print(f"Q6 - RGBA per split:\n{q6_split.to_string()}\n")
    print(f"Q6 - RGBA by Plane:\n{rgba['Plane'].value_counts().to_string()}\n\nQ6 - RGBA by US_Machine:\n{rgba['US_Machine'].value_counts().to_string()}\n")
    return {"q2_absent_count": int(len(absent)), "q3": q3, "q4_gt40": gt40_rows, "q5_portrait_count": int(len(portrait)), "q6_rgba_total": int(len(rgba))}


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = load_data(args.split_csv, args.stats)
    res_hash = analyze_hashes_and_uniformity(df, args.images_dir, args.hashes_csv, args.out_dir)
    res_split = run_split_checks(df, args.out_dir)
    (args.out_dir / "diagnostics_summary.json").write_text(json.dumps({**res_hash, **res_split}, indent=2), encoding="utf-8")
    print(f"Saved diagnostics to {args.out_dir} and hashes to {args.hashes_csv}")


if __name__ == "__main__":
    main()
