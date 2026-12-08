"""Patient-level train/val/test split using two-stage StratifiedGroupKFold."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments with relative paths for reproducibility."""
    parser = argparse.ArgumentParser(description="Create patient-level train/val/test split.")
    parser.add_argument("--csv", type=Path, default=Path("data/raw/FETAL_PLANES_DB_data_no_train.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/split"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def load_metadata(csv_path: Path) -> pd.DataFrame:
    """Load semicolon-separated CSV and strip stray whitespace from headers and strings."""
    df = pd.read_csv(csv_path, sep=";")
    df.columns = df.columns.str.strip()
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].map(lambda v: v.strip() if isinstance(v, str) else v)
    return df


def assign_splits(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Assign train/val/test splits without patient overlap via two-stage StratifiedGroupKFold."""
    n_rows = len(df)
    split = np.empty(n_rows, dtype=object)

    # Stage 1: isolate ~14.3% (1/7) as held-out test set grouped by patient.
    sgkf_test = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
    rem_pos, test_pos = next(sgkf_test.split(df, df["Plane"], df["Patient_num"]))
    split[test_pos] = "test"

    # Stage 2: split remaining ~85.7% into 1/6 (~14.3% total) val and 5/6 (~71.4% total) train.
    df_rem = df.iloc[rem_pos]
    sgkf_val = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=seed)
    train_sub, val_sub = next(sgkf_val.split(df_rem, df_rem["Plane"], df_rem["Patient_num"]))
    split[rem_pos[val_sub]] = "val"
    split[rem_pos[train_sub]] = "train"

    out = df.copy()
    out["split"] = split

    # Fail loudly if any row is unassigned/duplicated or any patient crosses split boundaries.
    assert len(out) == n_rows, f"Row count mismatch: {len(out)} != {n_rows}"
    assert set(out["split"].unique()) == {"train", "val", "test"}, f"Unexpected splits: {out['split'].unique()}"
    assert len(set(test_pos) & set(rem_pos[val_sub])) == 0
    assert len(set(test_pos) & set(rem_pos[train_sub])) == 0
    assert len(set(rem_pos[val_sub]) & set(rem_pos[train_sub])) == 0
    patient_split_counts = out.groupby("Patient_num")["split"].nunique()
    leaked = patient_split_counts[patient_split_counts > 1]
    assert leaked.empty, f"Patient leakage across splits detected for {len(leaked)} patients!"
    return out


def build_report(df: pd.DataFrame, out_dir: Path, dry_run: bool) -> dict:
    """Compute, print, and optionally save split balance and metadata stratification tables."""
    total = len(df)
    splits = ["train", "val", "test"]
    summary_rows = []
    for sp in splits:
        sub = df[df["split"] == sp]
        summary_rows.append({
            "split": sp,
            "images": int(len(sub)),
            "patients": int(sub["Patient_num"].nunique()),
            "pct_total_images": round(100.0 * len(sub) / total, 4),
        })
    summary_df = pd.DataFrame(summary_rows)
    print(f"Split overview:\n{summary_df.to_string(index=False)}\n")

    global_props = df["Plane"].value_counts(normalize=True) * 100.0
    class_rows = []
    for sp in splits:
        sub = df[df["split"] == sp]
        counts = sub["Plane"].value_counts()
        props = sub["Plane"].value_counts(normalize=True) * 100.0
        pat_counts = sub.groupby("Plane")["Patient_num"].nunique()
        for cls in sorted(global_props.index):
            sp_pct = float(props.get(cls, 0.0))
            gl_pct = float(global_props[cls])
            diff_pp = abs(sp_pct - gl_pct)
            if diff_pp > 2.0:
                print(f"WARNING: Class '{cls}' in split '{sp}' differs by {diff_pp:.2f} pp (split={sp_pct:.2f}%, global={gl_pct:.2f}%).")
            class_rows.append({
                "split": sp,
                "Plane": cls,
                "images": int(counts.get(cls, 0)),
                "distinct_patients": int(pat_counts.get(cls, 0)),
                "split_pct": round(sp_pct, 4),
                "global_pct": round(gl_pct, 4),
                "abs_diff_pp": round(diff_pp, 4),
            })
    class_df = pd.DataFrame(class_rows)
    print(f"\nClass counts, proportions & distinct patients per split:\n{class_df.to_string(index=False)}\n")

    machine_ct = pd.crosstab([df["split"], df["Plane"]], df["US_Machine"])
    op_ct = pd.crosstab(df["split"], df["Operator"])
    brain_ct = pd.crosstab(df["split"], df["Brain_plane"])
    print(f"Plane x US_Machine per split:\n{machine_ct.to_string()}\n")
    print(f"Operator counts per split:\n{op_ct.to_string()}\n")
    print(f"Brain_plane counts per split:\n{brain_ct.to_string()}\n")

    report = {
        "overview": summary_rows,
        "class_balance": class_rows,
        "operator_counts": op_ct.to_dict(),
        "brain_plane_counts": brain_ct.to_dict(),
    }
    if not dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        # Fixed LF terminator guarantees identical SHA-256 across runs.
        df.to_csv(out_dir / "split.csv", index=False, lineterminator="\n")
        summary_df.to_csv(out_dir / "split_overview.csv", index=False, lineterminator="\n")
        class_df.to_csv(out_dir / "split_class_balance.csv", index=False, lineterminator="\n")
        machine_ct.to_csv(out_dir / "split_plane_us_machine.csv", lineterminator="\n")
        op_ct.to_csv(out_dir / "split_operator_counts.csv", lineterminator="\n")
        brain_ct.to_csv(out_dir / "split_brain_plane_counts.csv", lineterminator="\n")
        (out_dir / "split_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved split and reports to {out_dir}")
    else:
        print("Dry-run enabled: no files written.")
    return report


def main() -> None:
    args = parse_args()
    df = load_metadata(args.csv)
    split_df = assign_splits(df, args.seed)
    build_report(split_df, args.out_dir, args.dry_run)


if __name__ == "__main__":
    main()
