"""Diagnostic metadata-only baseline evaluated on VAL ONLY to quantify shortcut signal."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # Allow direct script execution.

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from src.data.dataset import CLASSES


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments with relative defaults."""
    p = argparse.ArgumentParser(description="Metadata-only diagnostic baseline on val split.")
    p.add_argument("--split-csv", type=Path, default=Path("results/split/split.csv"))
    p.add_argument("--stats", type=Path, default=Path("results/eda/image_stats.csv"))
    p.add_argument("--out", type=Path, default=Path("results/baseline/metadata_baseline_val.json"))
    return p.parse_args()


def evaluate_predictions(y_true: pd.Series, y_pred) -> dict:
    """Compute macro-F1, balanced accuracy, accuracy, and per-class metrics."""
    prec, rec, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=CLASSES, zero_division=0)
    per_class = {
        cls: {
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(sup[i]),
        }
        for i, cls in enumerate(CLASSES)
    }
    return {
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "per_class": per_class,
    }


def main() -> None:
    args = parse_args()
    print("WARNING: diagnostic only; metadata must never be used as model input.\n")

    splits = pd.read_csv(args.split_csv)
    stats = pd.read_csv(args.stats)[["Image_name", "width", "height", "mode"]]
    df = splits.merge(stats, on="Image_name", how="inner")
    assert len(df) == len(splits), "Merged row count mismatch."

    df["aspect_ratio"] = df["width"] / df["height"]
    df["is_rgba"] = (df["mode"] == "RGBA").astype(int)

    # Strictly restrict fitting to train and evaluation to val; never touch test.
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    assert set(train_df["split"].unique()) == {"train"} and set(val_df["split"].unique()) == {"val"}

    num_cols = ["width", "height", "aspect_ratio", "is_rgba"]
    x1_tr, x1_va = train_df[num_cols].to_numpy(), val_df[num_cols].to_numpy()

    ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    cat_tr = ohe.fit_transform(train_df[["US_Machine", "Operator"]])
    cat_va = ohe.transform(val_df[["US_Machine", "Operator"]])
    x2_tr = pd.concat([train_df[num_cols], pd.DataFrame(cat_tr)], axis=1).to_numpy()
    x2_va = pd.concat([val_df[num_cols], pd.DataFrame(cat_va)], axis=1).to_numpy()

    y_tr, y_va = train_df["Plane"], val_df["Plane"]

    dummy = DummyClassifier(strategy="most_frequent").fit(x1_tr, y_tr)
    dt1 = DecisionTreeClassifier(max_depth=8, class_weight="balanced", random_state=42).fit(x1_tr, y_tr)
    dt2 = DecisionTreeClassifier(max_depth=8, class_weight="balanced", random_state=42).fit(x2_tr, y_tr)

    pred_dummy = dummy.predict(x1_va)
    pred_dt1 = dt1.predict(x1_va)
    pred_dt2 = dt2.predict(x2_va)
    cm_set2 = confusion_matrix(y_va, pred_dt2, labels=CLASSES)

    results = {
        "note": "diagnostic only; metadata must never be used as model input",
        "eval_split": "val",
        "dummy_most_frequent": evaluate_predictions(y_va, pred_dummy),
        "decision_tree_set1_image_dims": evaluate_predictions(y_va, pred_dt1),
        "decision_tree_set2_dims_machine_operator": {
            **evaluate_predictions(y_va, pred_dt2),
            "confusion_matrix_labels": CLASSES,
            "confusion_matrix": cm_set2.tolist(),
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")

    for name in ["dummy_most_frequent", "decision_tree_set1_image_dims", "decision_tree_set2_dims_machine_operator"]:
        r = results[name]
        print(f"[{name}] macro_f1={r['macro_f1']} | balanced_acc={r['balanced_accuracy']} | acc={r['accuracy']}")
        print(pd.DataFrame(r["per_class"]).T.to_string(), "\n")

    print("Confusion matrix (Set 2 on val, rows=true, cols=pred):")
    print(pd.DataFrame(cm_set2, index=CLASSES, columns=CLASSES).to_string())
    print(f"\nSaved baseline report to {args.out}")


if __name__ == "__main__":
    main()
