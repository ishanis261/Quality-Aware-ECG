"""Prepare multi-label PTB-XL diagnostic superclass targets (NORM, MI, STTC, HYP, CD)."""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Standard 5 PTB-XL diagnostic superclasses (order matches prompt specification)
DIAGNOSTIC_CLASSES: Tuple[str, ...] = ("NORM", "MI", "STTC", "HYP", "CD")
CLASS_TO_INDEX: Dict[str, int] = {name: idx for idx, name in enumerate(DIAGNOSTIC_CLASSES)}

DEFAULT_RAW_DATASET_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1"
)


def parse_scp_codes(raw_value: object) -> Dict[str, float]:
    """Parse a PTB-XL ``scp_codes`` entry into ``{scp_code: likelihood}``."""
    if isinstance(raw_value, dict):
        return {str(k): float(v) for k, v in raw_value.items()}
    if raw_value is None or (isinstance(raw_value, float) and pd.isna(raw_value)):
        return {}
    text = str(raw_value).strip()
    if not text:
        return {}
    try:
        parsed = ast.literal_eval(text)
    except (ValueError, SyntaxError) as exc:
        raise ValueError(f"Failed to parse scp_codes value: {raw_value!r}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected dict in scp_codes, got {type(parsed).__name__}")
    return {str(k): float(v) for k, v in parsed.items()}


def load_scp_superclass_map(scp_statements_path: Path) -> Dict[str, str]:
    """Load official PTB-XL ``scp_statements.csv`` diagnostic superclass mapping."""
    if not scp_statements_path.is_file():
        raise FileNotFoundError(
            f"Missing PTB-XL SCP mapping file: {scp_statements_path}. "
            "Provide scp_statements.csv from the PTB-XL dataset."
        )

    agg_df = pd.read_csv(scp_statements_path, index_col=0)
    required_cols = {"diagnostic", "diagnostic_class"}
    missing_cols = required_cols - set(agg_df.columns)
    if missing_cols:
        raise ValueError(
            f"Missing required column(s) {sorted(missing_cols)} in {scp_statements_path}."
        )

    diag_df = agg_df[agg_df["diagnostic"] == 1]
    mapping: Dict[str, str] = {}
    for code, row in diag_df.iterrows():
        superclass = row["diagnostic_class"]
        if pd.notna(superclass):
            sc_str = str(superclass).strip()
            if sc_str in CLASS_TO_INDEX:
                mapping[str(code)] = sc_str
    return mapping


def aggregate_diagnostic_superclasses(
    scp_codes: Dict[str, float],
    scp_map: Dict[str, str],
    min_likelihood: float = 0.0,
) -> List[str]:
    """Return sorted unique diagnostic superclasses present in ``scp_codes``."""
    found = {
        scp_map[code]
        for code, likelihood in scp_codes.items()
        if likelihood >= min_likelihood and code in scp_map
    }
    return [cls for cls in DIAGNOSTIC_CLASSES if cls in found]


def prepare_multilabel_dataframe(
    metadata_df: pd.DataFrame,
    scp_statements_path: Path,
    min_likelihood: float = 0.0,
    drop_unlabeled: bool = True,
) -> pd.DataFrame:
    """Attach multi-label binary columns ``NORM, MI, STTC, HYP, CD`` to PTB-XL metadata."""
    required_cols = {"ecg_id", "patient_id", "scp_codes", "strat_fold"}
    missing_cols = sorted(required_cols - set(metadata_df.columns))
    if missing_cols:
        raise ValueError(
            f"Input metadata is missing required column(s): {missing_cols}"
        )

    scp_map = load_scp_superclass_map(scp_statements_path)
    out = metadata_df.copy()

    parsed = out["scp_codes"].apply(parse_scp_codes)
    superclass_lists = parsed.apply(
        lambda codes: aggregate_diagnostic_superclasses(codes, scp_map, min_likelihood=min_likelihood)
    )
    out["diagnostic_superclasses"] = superclass_lists.apply(json.dumps)
    out["num_diagnostic_labels"] = superclass_lists.apply(len)

    for cls in DIAGNOSTIC_CLASSES:
        out[cls] = superclass_lists.apply(lambda items, target=cls: int(target in items))

    if drop_unlabeled:
        out = out[out["num_diagnostic_labels"] > 0].copy()

    return out.reset_index(drop=True)


def extract_multilabel_targets(df: pd.DataFrame) -> np.ndarray:
    """Extract binary multi-label target matrix of shape ``(N, 5)`` in canonical class order."""
    missing_cols = [cls for cls in DIAGNOSTIC_CLASSES if cls not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing multi-label target column(s): {missing_cols}. "
            "Run preprocessing/prepare_labels.py first."
        )
    return df[list(DIAGNOSTIC_CLASSES)].to_numpy(dtype=np.int64)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare multi-label PTB-XL diagnostic superclass CSV (NORM, MI, STTC, HYP, CD)."
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=DEFAULT_RAW_DATASET_DIR / "ptbxl_database.csv",
        help="Path to PTB-XL ptbxl_database.csv.",
    )
    parser.add_argument(
        "--scp-statements",
        type=Path,
        default=DEFAULT_RAW_DATASET_DIR / "scp_statements.csv",
        help="Path to PTB-XL scp_statements.csv.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "ptbxl_multilabel.csv",
        help="Output CSV path with multi-label binary columns.",
    )
    parser.add_argument(
        "--min-likelihood",
        type=float,
        default=0.0,
        help="Minimum SCP code likelihood threshold (default: 0.0, standard PTB-XL protocol).",
    )
    parser.add_argument(
        "--keep-unlabeled",
        action="store_true",
        help="Keep records that do not map to any diagnostic superclass.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input_csv.is_file():
        raise FileNotFoundError(
            f"Missing metadata CSV: {args.input_csv}. "
            "Ensure the PTB-XL dataset is downloaded under data/raw/."
        )

    df = pd.read_csv(args.input_csv)
    prepared = prepare_multilabel_dataframe(
        metadata_df=df,
        scp_statements_path=args.scp_statements,
        min_likelihood=args.min_likelihood,
        drop_unlabeled=not args.keep_unlabeled,
    )

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    prepared.to_csv(args.output_csv, index=False)

    print(f"Prepared {len(prepared)} records -> {args.output_csv}")
    print("Positive counts per superclass:")
    for cls in DIAGNOSTIC_CLASSES:
        print(f"  {cls}: {int(prepared[cls].sum())}")


if __name__ == "__main__":
    main()
