"""Patient-wise PTB-XL fold splitting (folds 1-8 train, fold 9 val, fold 10 test)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import pandas as pd

TRAIN_FOLDS = tuple(range(1, 9))
VAL_FOLD = 9
TEST_FOLD = 10


def split_by_ptbxl_folds(
    df: pd.DataFrame,
    fold_col: str = "strat_fold",
    patient_col: str = "patient_id",
) -> Dict[str, pd.DataFrame]:
    """Split PTB-XL records using standard folds 1-8 (train), 9 (val), 10 (test).

    Also verifies that no ``patient_id`` leaks across splits.
    """
    missing_cols = [col for col in (fold_col, patient_col) if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required column(s) for PTB-XL patient-wise splitting: {missing_cols}"
        )

    folds = pd.to_numeric(df[fold_col], errors="raise")
    train_df = df[folds.isin(TRAIN_FOLDS)].reset_index(drop=True)
    val_df = df[folds == VAL_FOLD].reset_index(drop=True)
    test_df = df[folds == TEST_FOLD].reset_index(drop=True)

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError(
            "One or more PTB-XL splits are empty "
            f"(train={len(train_df)}, val={len(val_df)}, test={len(test_df)}). "
            "Verify that 'strat_fold' contains folds 1-8, 9, and 10."
        )

    train_patients = set(train_df[patient_col].dropna().unique())
    val_patients = set(val_df[patient_col].dropna().unique())
    test_patients = set(test_df[patient_col].dropna().unique())

    overlap_tv = train_patients & val_patients
    overlap_tt = train_patients & test_patients
    overlap_vt = val_patients & test_patients
    if overlap_tv or overlap_tt or overlap_vt:
        raise ValueError(
            "Patient leakage detected across PTB-XL folds: "
            f"train∩val={len(overlap_tv)}, train∩test={len(overlap_tt)}, val∩test={len(overlap_vt)}."
        )

    return {"train": train_df, "val": val_df, "test": test_df}


def save_split_manifests(splits: Dict[str, pd.DataFrame], output_dir: Path) -> None:
    """Save ``train.csv``, ``val.csv``, and ``test.csv`` manifests to ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for split_name, split_df in splits.items():
        split_df.to_csv(output_dir / f"{split_name}.csv", index=False)


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Split multi-label PTB-XL dataset using patient-wise folds (1-8/9/10)."
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=project_root / "data" / "processed" / "ptbxl_multilabel.csv",
        help="Path to prepared multi-label PTB-XL CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "data" / "processed" / "splits",
        help="Directory to write train.csv, val.csv, and test.csv.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input_csv.is_file():
        raise FileNotFoundError(
            f"Missing prepared metadata CSV: {args.input_csv}. "
            "Run preprocessing/prepare_labels.py first."
        )

    df = pd.read_csv(args.input_csv)
    splits = split_by_ptbxl_folds(df)
    save_split_manifests(splits, args.output_dir)

    for split_name, part in splits.items():
        n_patients = part["patient_id"].nunique()
        print(f"{split_name:5s}: {len(part):6d} records | {n_patients:6d} unique patients -> {args.output_dir / f'{split_name}.csv'}")


if __name__ == "__main__":
    main()
