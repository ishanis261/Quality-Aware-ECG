"""WFDB-based ECG loader and 12-lead visualization utilities for PTB-XL (records500)."""

from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import wfdb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PTBXL_DATASET_DIR = PROJECT_ROOT / "data" / "ptb-xl"
DEFAULT_DATASET_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1"
)
DEFAULT_RECORD_PATH = "records500/00000/00001_hr"
DEFAULT_PLOT_PATH = PROJECT_ROOT / "outputs" / "plots" / "sample_12_lead_ecg.png"


def load_ptbxl_metadata(
    dataset_dir: str | Path = DEFAULT_PTBXL_DATASET_DIR,
) -> pd.DataFrame:
    """Load PTB-XL metadata only; waveform files remain on disk until requested."""
    metadata_path = Path(dataset_dir) / "ptbxl_database.csv"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"PTB-XL metadata not found: {metadata_path}")

    try:
        metadata = pd.read_csv(metadata_path, dtype={"scp_codes": str})
    except (OSError, UnicodeError, pd.errors.ParserError) as exc:
        raise ValueError(f"Could not read PTB-XL metadata '{metadata_path}': {exc}") from exc

    required = {"ecg_id", "filename_hr"}
    missing_columns = required.difference(metadata.columns)
    if missing_columns:
        raise ValueError(
            "PTB-XL metadata is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )
    if metadata["ecg_id"].isna().any() or metadata["ecg_id"].duplicated().any():
        raise ValueError("PTB-XL metadata must contain unique, non-empty ecg_id values.")
    return metadata


def search_ptbxl_metadata(
    metadata: pd.DataFrame,
    search_term: str,
    limit: int = 50,
) -> pd.DataFrame:
    """Return a bounded metadata search result without inspecting ECG waveforms."""
    if limit < 1:
        raise ValueError("Search result limit must be at least one.")
    query = search_term.strip()
    if not query:
        return metadata.iloc[0:0].copy()

    if query.isdecimal():
        exact = metadata.loc[
            pd.to_numeric(metadata["ecg_id"], errors="coerce").eq(int(query))
        ]
        if not exact.empty:
            return exact.head(limit).copy()

    searchable_columns = [
        column
        for column in ("ecg_id", "patient_id", "filename_hr", "scp_codes")
        if column in metadata.columns
    ]
    matches = pd.Series(False, index=metadata.index)
    for column in searchable_columns:
        matches |= metadata[column].astype("string").str.contains(
            query, case=False, regex=False, na=False
        )
    return metadata.loc[matches].head(limit).copy()


def resolve_ptbxl_record_path(
    filename_hr: str | Path,
    dataset_dir: str | Path = DEFAULT_PTBXL_DATASET_DIR,
) -> Path:
    """Resolve a PTB-XL metadata filename to an existing records500 WFDB base path."""
    value = str(filename_hr).strip()
    if not value or value.lower() == "nan":
        raise ValueError("PTB-XL filename_hr must contain a record path.")

    relative_path = PurePosixPath(value.replace("\\", "/"))
    if (
        relative_path.is_absolute()
        or ".." in relative_path.parts
        or len(relative_path.parts) < 3
        or relative_path.parts[0] != "records500"
    ):
        raise ValueError(
            f"PTB-XL filename_hr must be a relative records500 path: {filename_hr!r}."
        )

    root = Path(dataset_dir).resolve()
    record_base = root.joinpath(*relative_path.parts)
    if record_base.suffix.lower() in {".hea", ".dat"}:
        record_base = record_base.with_suffix("")
    record_base = record_base.resolve()

    try:
        record_base.relative_to((root / "records500").resolve())
    except ValueError as exc:
        raise ValueError(
            f"PTB-XL record path escapes the records500 directory: {filename_hr!r}."
        ) from exc

    missing = [
        str(path)
        for path in (record_base.with_suffix(".hea"), record_base.with_suffix(".dat"))
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"Missing WFDB recording file(s) for '{filename_hr}': {', '.join(missing)}"
        )
    return record_base


def load_ptbxl_record(
    filename_hr: str | Path,
    dataset_dir: str | Path = DEFAULT_PTBXL_DATASET_DIR,
) -> tuple[np.ndarray, float, list[str], list[str]]:
    """Load one selected PTB-XL high-resolution WFDB record, preserving units and leads."""
    record_base = resolve_ptbxl_record_path(filename_hr, dataset_dir)
    return load_ecg_record(
        record_path=record_base,
        dataset_dir=dataset_dir,
        return_units=True,
    )


def _resolve_record_base(record_path: str | Path, dataset_dir: str | Path) -> Path:
    """Resolve and validate the WFDB record base path (without .hea/.dat extension)."""
    dataset_root = Path(dataset_dir)
    if not dataset_root.exists():
        raise FileNotFoundError(f"PTB-XL dataset directory not found: {dataset_root}")

    rel_path = Path(record_path)
    if rel_path.suffix in {".hea", ".dat"}:
        rel_path = rel_path.with_suffix("")

    record_base = rel_path if rel_path.is_absolute() else dataset_root / rel_path
    hea_file = record_base.with_suffix(".hea")
    dat_file = record_base.with_suffix(".dat")

    missing = [str(p) for p in (hea_file, dat_file) if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing WFDB recording file(s) for '{record_path}': {', '.join(missing)}"
        )

    return record_base


def load_ecg_record(
    record_path: str | Path = DEFAULT_RECORD_PATH,
    dataset_dir: str | Path = DEFAULT_DATASET_DIR,
    return_units: bool = False,
) -> (
    tuple[np.ndarray, float, list[str]]
    | tuple[np.ndarray, float, list[str], list[str]]
):
    """Load a 12-lead ECG recording using WFDB.

    Args:
        record_path: Relative path under dataset_dir (e.g. 'records500/00000/00001_hr')
            or absolute path without extension.
        dataset_dir: Root directory of the extracted PTB-XL dataset.
        return_units: When True, also return the per-lead WFDB unit strings.

    Returns:
        (signal, fs, lead_names) by default, or (signal, fs, lead_names, units)
        when return_units is True.
    """
    record_base = _resolve_record_base(record_path, dataset_dir)

    try:
        record_reader = getattr(wfdb, "read_record", None)
        if record_reader is not None:
            record = record_reader(
                str(record_base),
                layout="uniform",
                kind="physical",
            )
            signal = np.asarray(record.signals.values, dtype=np.float64)
            fs = float(record.metadata.fs)
            lead_names = [channel.name for channel in record.metadata.signals]
            units = [
                channel.units if channel.units is not None else ""
                for channel in record.metadata.signals
            ]
        else:
            record = wfdb.rdrecord(str(record_base))
            if record.p_signal is None:
                raise ValueError(
                    f"WFDB record '{record_base}' contains no physical signal data."
                )
            signal = np.asarray(record.p_signal, dtype=np.float64)
            fs = float(record.fs)
            lead_names = list(record.sig_name)
            units = (
                [unit if unit is not None else "" for unit in record.units]
                if record.units
                else ["mV"] * len(lead_names)
            )
    except Exception as exc:
        raise RuntimeError(f"Failed to load WFDB record '{record_base}': {exc}") from exc

    if return_units:
        return signal, fs, lead_names, units
    return signal, fs, lead_names


def verify_ecg_data(
    signal: np.ndarray,
    fs: float,
    lead_names: Sequence[str],
) -> dict[str, object]:
    """Print and return key properties of a loaded ECG signal."""
    n_samples, n_leads = signal.shape
    duration_sec = n_samples / fs
    matches_expected = (n_samples == 5000) and (n_leads == 12) and (fs == 500.0)

    print("=== ECG Signal Verification ===")
    print(f"Sampling frequency : {fs:g} Hz")
    print(f"Number of leads    : {n_leads}")
    print(f"Number of samples  : {n_samples}")
    print(f"Recording duration : {duration_sec:.2f} s")
    print(f"Lead names         : {', '.join(lead_names)}")
    print(f"Signal dimensions  : {signal.shape}")
    print(
        "Matches 5000 samples, 12 leads, 500 Hz: "
        f"{'YES' if matches_expected else 'NO'}"
    )

    return {
        "fs": fs,
        "n_leads": n_leads,
        "n_samples": n_samples,
        "duration_sec": duration_sec,
        "lead_names": list(lead_names),
        "shape": signal.shape,
        "matches_expected": matches_expected,
    }


def plot_12_lead_ecg(
    signal: np.ndarray,
    fs: float,
    lead_names: Sequence[str],
    units: Sequence[str] | None = None,
    output_path: str | Path = DEFAULT_PLOT_PATH,
    record_label: str = DEFAULT_RECORD_PATH,
) -> Path:
    """Plot all 12 ECG leads in individual subplots and save the figure."""
    n_samples, n_leads = signal.shape
    time_sec = np.arange(n_samples, dtype=np.float64) / fs
    lead_units = list(units) if units is not None else ["mV"] * n_leads

    n_rows, n_cols = 6, 2
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(16, 13),
        sharex=True,
        constrained_layout=True,
    )

    for idx in range(n_leads):
        # Place leads 0-5 down the left column and 6-11 down the right column
        row = idx % n_rows
        col = idx // n_rows
        ax = axes[row, col]

        unit = lead_units[idx] if idx < len(lead_units) and lead_units[idx] else "mV"
        ax.plot(time_sec, signal[:, idx], color="#1f4e79", linewidth=0.9)
        ax.set_title(f"Lead {lead_names[idx]}", fontsize=10, fontweight="bold", loc="left")
        ax.set_ylabel(f"Amplitude ({unit})", fontsize=8)
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)

        if row == n_rows - 1:
            ax.set_xlabel("Time (s)", fontsize=9)

    for idx in range(n_leads, n_rows * n_cols):
        row = idx % n_rows
        col = idx // n_rows
        axes[row, col].axis("off")

    fig.suptitle(
        f"12-Lead ECG Recording ({record_label} | {fs:g} Hz | {n_samples / fs:.1f} s)",
        fontsize=13,
        fontweight="bold",
    )

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=150)
    plt.close(fig)
    return out_file


def main() -> None:
    """Load, verify, and visualize the first PTB-XL 500 Hz sample."""
    signal, fs, lead_names, units = load_ecg_record(
        record_path=DEFAULT_RECORD_PATH,
        dataset_dir=DEFAULT_DATASET_DIR,
        return_units=True,
    )
    print(f"Loaded record      : {DEFAULT_RECORD_PATH}")
    print(f"WFDB units         : {', '.join(units)}")
    verify_ecg_data(signal, fs, lead_names)

    saved_plot = plot_12_lead_ecg(
        signal=signal,
        fs=fs,
        lead_names=lead_names,
        units=units,
        output_path=DEFAULT_PLOT_PATH,
        record_label=DEFAULT_RECORD_PATH,
    )
    print(f"Saved 12-lead plot : {saved_plot}")


if __name__ == "__main__":
    main()
