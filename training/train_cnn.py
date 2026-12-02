"""Train multi-label 1D CNN on preprocessed 12-lead ECG waveforms (PTB-XL folds 1-8/9/10)."""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.metrics import (
    compute_multilabel_metrics,
    format_metrics_summary,
    save_confusion_matrices_plot,
    save_metrics_json,
    save_per_label_csv,
)
from models.cnn_model import ECG1DCNN, save_cnn_checkpoint
from preprocessing.prepare_labels import (
    DEFAULT_RAW_DATASET_DIR,
    DIAGNOSTIC_CLASSES,
    extract_multilabel_targets,
    prepare_multilabel_dataframe,
)
from preprocessing.split_dataset import split_by_ptbxl_folds
from src.ecg_loader import load_ecg_record
from src.preprocessing import FILTER_ORDER, HIGHCUT_HZ, LOWCUT_HZ, preprocess_ecg_signal


def _to_channels_first(arr: np.ndarray) -> np.ndarray:
    """Convert waveform array from ``(T, 12)`` or ``(N, T, 12)`` to channels-first."""
    if arr.ndim == 2:
        if arr.shape[1] == 12:
            return arr.T
        if arr.shape[0] == 12:
            return arr
        raise ValueError(f"Expected 12-lead 2D signal, got shape {arr.shape}.")
    if arr.ndim == 3:
        if arr.shape[2] == 12 and arr.shape[1] != 12:
            return np.transpose(arr, (0, 2, 1))
        if arr.shape[1] == 12:
            return arr
        raise ValueError(f"Expected 12-lead 3D signal array, got shape {arr.shape}.")
    raise ValueError(f"Expected 2D or 3D signal array, got {arr.ndim}D shape {arr.shape}.")


class ECGWaveformDataset(Dataset):
    """PyTorch Dataset yielding per-lead normalized (12, T) waveforms and multi-label targets."""

    def __init__(
        self,
        signals: np.ndarray,
        targets: np.ndarray,
        normalize_per_lead: bool = True,
    ) -> None:
        self.signals = _to_channels_first(np.asarray(signals, dtype=np.float32))
        self.targets = np.asarray(targets, dtype=np.float32)
        self.normalize_per_lead = normalize_per_lead

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        waveform = self.signals[idx]
        if self.normalize_per_lead:
            mean = waveform.mean(axis=-1, keepdims=True)
            std = waveform.std(axis=-1, keepdims=True) + 1e-6
            waveform = (waveform - mean) / std
        return torch.from_numpy(waveform.copy()), torch.from_numpy(self.targets[idx].copy())


def _resolve_npz_path(row: pd.Series, processed_dir: Path) -> Optional[Path]:
    """Locate a per-record preprocessed ``.npz`` file matching ``src/preprocessing.py`` output."""
    if "processed_path" in row.index and pd.notna(row["processed_path"]):
        candidate = Path(str(row["processed_path"]))
        if not candidate.is_absolute():
            candidate = PROJECT_ROOT / candidate
        if candidate.is_file():
            return candidate

    candidates: List[Path] = []
    if "ecg_id" in row.index and pd.notna(row["ecg_id"]):
        ecg_id_int = int(row["ecg_id"])
        candidates.append(processed_dir / f"{ecg_id_int:05d}_hr_preprocessed.npz")
        candidates.append(processed_dir / f"{ecg_id_int:05d}_lr_preprocessed.npz")

    for rec_col in ("filename_hr", "filename_lr"):
        if rec_col in row.index and pd.notna(row[rec_col]):
            stem = Path(str(row[rec_col])).stem
            candidates.append(processed_dir / f"{stem}_preprocessed.npz")
            candidates.append(processed_dir / f"{stem}.npz")

    for path in candidates:
        if path.is_file():
            return path
    return None


def load_preprocessed_waveforms_for_splits(
    split_df: pd.DataFrame,
    processed_dir: Path,
    raw_dataset_dir: Optional[Path] = None,
    signals_npy: Optional[Path] = None,
    use_low_res: bool = False,
) -> Tuple[np.ndarray, float]:
    """Load preprocessed 12-lead ECG waveforms aligned with ``split_df``.

    Resolution order (real data only):
      1. Consolidated ``signals_npy`` (or ``processed_dir / 'signals.npy'``) indexed by
         ``signal_index`` / ``sample_index``.
      2. Per-record ``.npz`` files in ``processed_dir`` written by ``src.preprocessing.save_processed_ecg``.
      3. Direct loading + bandpass filtering from PTB-XL WFDB files via
         ``src.ecg_loader.load_ecg_record`` and ``src.preprocessing.preprocess_ecg_signal``.
    """
    npy_candidate = signals_npy or (processed_dir / "signals.npy")
    if npy_candidate.is_file():
        all_signals = np.load(npy_candidate, mmap_mode="r")
        idx_col = "signal_index" if "signal_index" in split_df.columns else (
            "sample_index" if "sample_index" in split_df.columns else None
        )
        if idx_col is None:
            raise ValueError(
                f"Found {npy_candidate}, but metadata is missing 'signal_index' or 'sample_index' column."
            )
        selected = np.asarray(all_signals[split_df[idx_col].to_numpy(dtype=int)], dtype=np.float32)
        selected = _to_channels_first(selected)
        fs_val = float(split_df["fs"].iloc[0]) if "fs" in split_df.columns else (
            100.0 if selected.shape[-1] == 1000 else 500.0
        )
        return selected, fs_val

    # Check if per-record preprocessed .npz files exist
    first_npz = _resolve_npz_path(split_df.iloc[0], processed_dir) if len(split_df) > 0 else None
    if first_npz is not None:
        loaded_signals: List[np.ndarray] = []
        detected_fs: Optional[float] = None
        for _, row in split_df.iterrows():
            npz_path = _resolve_npz_path(row, processed_dir)
            if npz_path is None:
                raise FileNotFoundError(
                    f"Missing preprocessed .npz file for ecg_id={row.get('ecg_id')} under {processed_dir}."
                )
            with np.load(npz_path, allow_pickle=False) as data:
                if "signal" not in data:
                    raise KeyError(f"Expected 'signal' key in {npz_path}.")
                sig = _to_channels_first(np.asarray(data["signal"], dtype=np.float32))
                rec_fs = float(data["fs"]) if "fs" in data else (100.0 if sig.shape[-1] == 1000 else 500.0)
                if detected_fs is None:
                    detected_fs = rec_fs
                elif not np.isclose(detected_fs, rec_fs):
                    raise ValueError(f"Inconsistent sampling rates in {processed_dir}: {detected_fs} vs {rec_fs}")
                loaded_signals.append(sig)
        return np.stack(loaded_signals, axis=0), float(detected_fs or 500.0)

    # Fallback: preprocess raw PTB-XL WFDB records directly using Sowmya's src modules
    rec_col = "filename_lr" if use_low_res else "filename_hr"
    if raw_dataset_dir is not None and raw_dataset_dir.is_dir():
        if rec_col not in split_df.columns:
            raise ValueError(f"Metadata is missing required WFDB path column '{rec_col}'.")

        loaded_signals = []
        detected_fs = None
        for _, row in split_df.iterrows():
            raw_sig, fs, _ = load_ecg_record(row[rec_col], dataset_dir=raw_dataset_dir)
            proc_sig, _ = preprocess_ecg_signal(
                raw_signal=raw_sig,
                fs=fs,
                lowcut_hz=LOWCUT_HZ,
                highcut_hz=HIGHCUT_HZ,
                order=FILTER_ORDER,
            )
            sig_cf = _to_channels_first(proc_sig.astype(np.float32))
            if detected_fs is None:
                detected_fs = float(fs)
            elif not np.isclose(detected_fs, float(fs)):
                raise ValueError(f"Inconsistent sampling rates across WFDB records: {detected_fs} vs {fs}")
            loaded_signals.append(sig_cf)
        return np.stack(loaded_signals, axis=0), float(detected_fs or (100.0 if use_low_res else 500.0))

    raise FileNotFoundError(
        "No real preprocessed 12-lead ECG waveform files were found. Checked:\n"
        f"  1) Consolidated array: {npy_candidate}\n"
        f"  2) Per-record preprocessed .npz files in: {processed_dir}\n"
        f"  3) Raw PTB-XL WFDB directory: {raw_dataset_dir}\n"
        "Provide actual preprocessed waveforms or the PTB-XL dataset before running training/train_cnn.py."
    )


def _compute_pos_weights(Y_train: np.ndarray) -> torch.Tensor:
    """Compute per-class positive loss weights (neg/pos) for multi-label BCEWithLogitsLoss."""
    pos = Y_train.sum(axis=0).astype(np.float32)
    neg = (len(Y_train) - pos).astype(np.float32)
    weights = np.where(pos > 0, neg / np.maximum(pos, 1.0), 1.0)
    return torch.tensor(weights, dtype=torch.float32)


@torch.no_grad()
def evaluate_cnn_loader(
    model: ECG1DCNN,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    threshold: float = 0.5,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate 1D CNN on a DataLoader and return loss, targets, binary preds, and probabilities."""
    model.eval()
    total_loss = 0.0
    total_items = 0
    all_targets: List[np.ndarray] = []
    all_probs: List[np.ndarray] = []

    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)
        logits = model(x_batch)
        loss = criterion(logits, y_batch)
        probs = torch.sigmoid(logits)

        bsz = y_batch.size(0)
        total_loss += float(loss.item()) * bsz
        total_items += bsz
        all_targets.append(y_batch.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    y_true = np.concatenate(all_targets, axis=0).astype(int)
    y_proba = np.concatenate(all_probs, axis=0)
    y_pred = (y_proba >= threshold).astype(int)
    return total_loss / max(total_items, 1), y_true, y_pred, y_proba


def _load_or_prepare_metadata(
    metadata_csv: Path,
    raw_dataset_dir: Path,
) -> pd.DataFrame:
    """Load prepared multi-label metadata CSV or build it from raw PTB-XL CSVs."""
    if metadata_csv.is_file():
        df = pd.read_csv(metadata_csv)
    else:
        raw_csv = raw_dataset_dir / "ptbxl_database.csv"
        scp_csv = raw_dataset_dir / "scp_statements.csv"
        if not raw_csv.is_file():
            raise FileNotFoundError(
                f"Missing prepared metadata CSV ({metadata_csv}) and raw PTB-XL CSV ({raw_csv})."
            )
        raw_df = pd.read_csv(raw_csv)
        df = prepare_multilabel_dataframe(raw_df, scp_statements_path=scp_csv)

    missing_labels = [cls for cls in DIAGNOSTIC_CLASSES if cls not in df.columns]
    if missing_labels:
        scp_csv = raw_dataset_dir / "scp_statements.csv"
        if "scp_codes" in df.columns and scp_csv.is_file():
            df = prepare_multilabel_dataframe(df, scp_statements_path=scp_csv)
        else:
            raise ValueError(
                f"Metadata CSV {metadata_csv} is missing multi-label columns {missing_labels}."
            )
    return df


def _parse_metadata_list(raw_value: object) -> List[str]:
    """Parse JSON-like PTB-XL label metadata without making up assignments."""
    if raw_value is None or (isinstance(raw_value, float) and pd.isna(raw_value)):
        return []
    try:
        parsed = json.loads(str(raw_value))
    except (json.JSONDecodeError, TypeError):
        try:
            parsed = ast.literal_eval(str(raw_value))
        except (ValueError, SyntaxError):
            return []
    if isinstance(parsed, list):
        return [str(item) for item in parsed]
    if isinstance(parsed, dict):
        return [str(key) for key in parsed]
    return []


def _diagnostic_superclass_targets(metadata_df: pd.DataFrame) -> np.ndarray:
    """Map the available diagnostic metadata to NORM, MI, STTC, HYP, and CD."""
    code_to_class = {
        "NORM": "NORM",
        "IMI": "MI", "AMI": "MI", "ILMI": "MI", "ALMI": "MI", "LMI": "MI",
        "ASMI": "MI", "PMI": "MI", "SEMI": "MI",
        "NDT": "STTC", "NST_": "STTC", "ISC_": "STTC", "ISCAL": "STTC",
        "ISCIN": "STTC", "ISCIL": "STTC", "ISCAS": "STTC", "ISCAN": "STTC",
        "ISCLA": "STTC", "ISCAE": "STTC", "STD": "STTC", "STE": "STTC",
        "LVH": "HYP", "RVH": "HYP", "SEHYP": "HYP",
        "LPFB": "CD", "RBBB": "CD", "LBBB": "CD", "LAFB": "CD", "IRBBB": "CD",
        "1AVB": "CD", "2AVB": "CD", "3AVB": "CD", "CRBBB": "CD", "CLBBB": "CD",
        "IVCD": "CD", "WPW": "CD",
    }
    targets = np.zeros((len(metadata_df), len(DIAGNOSTIC_CLASSES)), dtype=np.float32)

    for row_idx, row in metadata_df.iterrows():
        codes: List[str] = []
        if "diagnostic_labels_json" in row:
            codes.extend(_parse_metadata_list(row["diagnostic_labels_json"]))
        if "diagnostic_codes_json" in row:
            parsed = _parse_metadata_list(row["diagnostic_codes_json"])
            codes.extend(parsed)

        for code in codes:
            code = str(code).strip().upper()
            target_class = code_to_class.get(code)
            if target_class in DIAGNOSTIC_CLASSES:
                targets[row_idx, DIAGNOSTIC_CLASSES.index(target_class)] = 1.0

    return targets


def train_cnn(
    metadata_csv: Path,
    processed_dir: Path,
    raw_dataset_dir: Path,
    saved_models_dir: Path,
    reports_dir: Path,
    signals_npy: Optional[Path] = None,
    use_low_res: bool = False,
    epochs: int = 30,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    base_channels: int = 32,
    dropout: float = 0.30,
    threshold: float = 0.5,
    seed: int = 42,
) -> Dict[str, object]:
    """Train multi-label 1D CNN on PTB-XL folds 1-8, validate on 9, and test on 10."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    meta_df = _load_or_prepare_metadata(metadata_csv, raw_dataset_dir)
    splits = split_by_ptbxl_folds(meta_df)

    train_signals, fs_train = load_preprocessed_waveforms_for_splits(
        splits["train"], processed_dir, raw_dataset_dir, signals_npy=signals_npy, use_low_res=use_low_res
    )
    val_signals, fs_val = load_preprocessed_waveforms_for_splits(
        splits["val"], processed_dir, raw_dataset_dir, signals_npy=signals_npy, use_low_res=use_low_res
    )
    test_signals, fs_test = load_preprocessed_waveforms_for_splits(
        splits["test"], processed_dir, raw_dataset_dir, signals_npy=signals_npy, use_low_res=use_low_res
    )

    if not (np.isclose(fs_train, fs_val) and np.isclose(fs_train, fs_test)):
        raise ValueError(f"Sampling rate mismatch across splits: {fs_train}, {fs_val}, {fs_test}")

    Y_train = extract_multilabel_targets(splits["train"])
    Y_val = extract_multilabel_targets(splits["val"])
    Y_test = extract_multilabel_targets(splits["test"])

    train_ds = ECGWaveformDataset(train_signals, Y_train)
    val_ds = ECGWaveformDataset(val_signals, Y_val)
    test_ds = ECGWaveformDataset(test_signals, Y_test)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    n_leads = train_ds.signals.shape[1]
    n_samples = train_ds.signals.shape[2]
    model = ECG1DCNN(
        in_channels=n_leads,
        num_classes=len(DIAGNOSTIC_CLASSES),
        base_channels=base_channels,
        dropout=dropout,
        use_reliability=False,
    ).to(device)

    pos_weight = _compute_pos_weights(Y_train).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    best_val_macro_f1 = -1.0
    checkpoint_path = saved_models_dir / "cnn_model.pt"
    history: List[Dict[str, float | Optional[float]]] = []

    print(
        f"Training 1D CNN on {len(train_ds)} train / {len(val_ds)} val / {len(test_ds)} test records "
        f"({n_leads} leads, {n_samples} samples @ {fs_train:g} Hz)"
    )

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0

        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            bsz = y_batch.size(0)
            running_loss += float(loss.item()) * bsz
            seen += bsz

        scheduler.step()
        train_loss = running_loss / max(seen, 1)
        val_loss, val_y, val_pred, val_proba = evaluate_cnn_loader(
            model, val_loader, criterion, device, threshold=threshold
        )
        val_metrics = compute_multilabel_metrics(
            val_y, val_pred, val_proba, class_names=DIAGNOSTIC_CLASSES
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_macro_f1": val_metrics["macro_f1"],
                "val_macro_auroc": val_metrics["macro_auroc"],
            }
        )

        if val_metrics["macro_f1"] >= best_val_macro_f1:
            best_val_macro_f1 = val_metrics["macro_f1"]
            save_cnn_checkpoint(
                model=model,
                path=checkpoint_path,
                class_names=DIAGNOSTIC_CLASSES,
                sampling_rate=fs_train,
                num_samples=n_samples,
                metadata={"epoch": epoch, "best_val_macro_f1": best_val_macro_f1},
            )

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | val_macro_f1={val_metrics['macro_f1']:.4f}"
        )

    # Evaluate best checkpoint on patient-wise test fold (fold 10)
    best_state = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(best_state["model_state_dict"])
    test_loss, test_y, test_pred, test_proba = evaluate_cnn_loader(
        model, test_loader, criterion, device, threshold=threshold
    )
    test_metrics = compute_multilabel_metrics(
        test_y, test_pred, test_proba, class_names=DIAGNOSTIC_CLASSES
    )

    report = {
        "model": "1d_cnn_multilabel",
        "artifact_path": str(checkpoint_path),
        "device": str(device),
        "sampling_rate_hz": fs_train,
        "signal_shape": [n_leads, n_samples],
        "split_sizes": {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)},
        "best_val_macro_f1": best_val_macro_f1,
        "test_loss": test_loss,
        "test_metrics": test_metrics,
        "history": history,
    }
    save_metrics_json(report, reports_dir / "cnn_training_report.json")
    save_per_label_csv(test_metrics, reports_dir / "1d_cnn_per_label_metrics.csv")
    save_confusion_matrices_plot(test_metrics, "1D CNN", reports_dir / "1d_cnn_confusion_matrices.png")
    print(format_metrics_summary("1D CNN (Fold 10 Test)", test_metrics))
    return report


def train_cnn_smoke_test(
    metadata_csv: Path,
    processed_dir: Path,
    saved_models_dir: Path,
    reports_dir: Path,
    epochs: int = 10,
    batch_size: int = 4,
    learning_rate: float = 1e-3,
    seed: int = 42,
) -> Dict[str, object]:
    """Run a clearly labelled small-data smoke test; never presents this as PTB-XL validation."""
    if not metadata_csv.is_file():
        raise FileNotFoundError(f"Missing metadata CSV: {metadata_csv}")

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(metadata_csv)
    if "record_id" not in df.columns:
        raise ValueError("Smoke-test metadata is missing 'record_id'.")

    missing_labels = [c for c in ("diagnostic_labels_json", "diagnostic_codes_json") if c not in df.columns]
    if missing_labels:
        raise ValueError(f"Smoke-test metadata is missing diagnostic columns: {missing_labels}")

    signals: List[np.ndarray] = []
    matched_rows: List[pd.Series] = []
    detected_fs: Optional[float] = None

    for _, row in df.iterrows():
        record_id = str(row["record_id"])
        npz_path = processed_dir / record_id / f"{record_id}_preprocessed.npz"
        if not npz_path.is_file():
            raise FileNotFoundError(f"Missing preprocessed waveform for record_id={record_id}: {npz_path}")

        with np.load(npz_path, allow_pickle=False) as data:
            if "signal" not in data:
                raise KeyError(f"NPZ {npz_path} does not contain a 'signal' array.")
            sig = np.asarray(data["signal"], dtype=np.float32)
            if sig.shape != (5000, 12):
                raise ValueError(f"Unexpected signal shape in {npz_path}: {sig.shape}; expected (5000, 12)")
            fs = float(data["fs"]) if "fs" in data else 500.0
            if detected_fs is None:
                detected_fs = fs
            elif not np.isclose(detected_fs, fs):
                raise ValueError(f"Sampling-rate mismatch in smoke-test data: {detected_fs} vs {fs}")

        signals.append(_to_channels_first(sig))
        matched_rows.append(row)

    if len(signals) < 4:
        raise ValueError("At least 4 records are required for the small-data smoke test.")

    smoke_df = pd.DataFrame(matched_rows).reset_index(drop=True)
    Y = _diagnostic_superclass_targets(smoke_df)

    indices = np.arange(len(signals))
    train_idx, holdout_idx = train_test_split(indices, test_size=max(4, len(indices) // 3), random_state=seed, shuffle=True)
    val_idx, test_idx = train_test_split(holdout_idx, test_size=len(holdout_idx) // 2, random_state=seed, shuffle=True)

    all_signals = np.stack(signals, axis=0)
    train_ds = ECGWaveformDataset(all_signals[train_idx], Y[train_idx])
    val_ds = ECGWaveformDataset(all_signals[val_idx], Y[val_idx])
    test_ds = ECGWaveformDataset(all_signals[test_idx], Y[test_idx])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    n_leads = train_ds.signals.shape[1]
    n_samples = train_ds.signals.shape[2]
    model = ECG1DCNN(
        in_channels=n_leads,
        num_classes=len(DIAGNOSTIC_CLASSES),
        base_channels=32,
        dropout=0.30,
        use_reliability=False,
    ).to(device)

    pos_weight = _compute_pos_weights(Y[train_idx]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    saved_models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = saved_models_dir / "cnn_model.pt"
    history: List[Dict[str, float | Optional[float]]] = []
    best_val_macro_f1 = -1.0

    print(
        f"SMOKE TEST (no official PTB-XL strat_fold metadata): "
        f"{len(train_ds)} train / {len(val_ds)} val / {len(test_ds)} test records "
        f"({n_leads} leads, {n_samples} samples @ {detected_fs:g} Hz)"
    )

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad()
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            seen += y_batch.size(0)
            running_loss += float(loss.item()) * y_batch.size(0)

        train_loss = running_loss / max(seen, 1)
        val_loss, val_y, val_pred, val_proba = evaluate_cnn_loader(
            model, val_loader, criterion, device, threshold=0.5
        )
        val_metrics = compute_multilabel_metrics(
            val_y, val_pred, val_proba, class_names=DIAGNOSTIC_CLASSES
        )
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_macro_f1": val_metrics["macro_f1"],
            "val_macro_auroc": val_metrics["macro_auroc"],
        })

        if val_metrics["macro_f1"] >= best_val_macro_f1:
            best_val_macro_f1 = val_metrics["macro_f1"]
            save_cnn_checkpoint(
                model=model,
                path=checkpoint_path,
                class_names=DIAGNOSTIC_CLASSES,
                sampling_rate=float(detected_fs or 500.0),
                num_samples=n_samples,
                metadata={
                    "mode": "small_data_smoke_test",
                    "epoch": epoch,
                    "official_strat_fold_used": False,
                    "patient_wise_official_validation": False,
                },
            )

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | val_macro_f1={val_metrics['macro_f1']:.4f}"
        )

    best_state = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(best_state["model_state_dict"])
    test_loss, test_y, test_pred, test_proba = evaluate_cnn_loader(
        model, test_loader, criterion, device, threshold=0.5
    )
    test_metrics = compute_multilabel_metrics(
        test_y, test_pred, test_proba, class_names=DIAGNOSTIC_CLASSES
    )

    report = {
        "model": "1d_cnn_multilabel",
        "mode": "small_data_smoke_test",
        "purpose": "Pipeline and data-loading verification only; not a valid clinical or generalization performance estimate.",
        "official_strat_fold_available": False,
        "official_strat_fold_used": False,
        "missing_metadata": ["strat_fold"],
        "artifact_path": str(checkpoint_path),
        "device": str(device),
        "sampling_rate_hz": detected_fs,
        "signal_shape": [n_leads, n_samples],
        "signal_layout": "(12, 5000)",
        "split_sizes": {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)},
        "random_seed": seed,
        "batch_size": batch_size,
        "epochs_requested": epochs,
        "optimizer": "Adam",
        "loss": "BCEWithLogitsLoss",
        "classes": list(DIAGNOSTIC_CLASSES),
        "train_record_ids": [str(smoke_df.iloc[i]["record_id"]) for i in train_idx],
        "val_record_ids": [str(smoke_df.iloc[i]["record_id"]) for i in val_idx],
        "test_record_ids": [str(smoke_df.iloc[i]["record_id"]) for i in test_idx],
        "best_val_macro_f1": best_val_macro_f1,
        "test_loss": test_loss,
        "test_metrics": test_metrics,
        "history": history,
    }
    save_metrics_json(report, reports_dir / "cnn_training_report.json")
    save_per_label_csv(test_metrics, reports_dir / "1d_cnn_per_label_metrics.csv")
    save_confusion_matrices_plot(test_metrics, "1D CNN Smoke Test", reports_dir / "1d_cnn_confusion_matrices.png")
    print(format_metrics_summary("1D CNN Smoke Test", test_metrics))
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train multi-label 1D CNN on preprocessed 12-lead ECG data.")
    parser.add_argument(
        "--metadata-csv",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "ptbxl_multilabel.csv",
        help="Prepared multi-label metadata CSV with strat_fold and patient_id.",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed",
        help="Directory containing preprocessed ECG waveforms (.npy or per-record .npz).",
    )
    parser.add_argument(
        "--signals-npy",
        type=Path,
        default=None,
        help="Optional explicit path to consolidated preprocessed waveform .npy array.",
    )
    parser.add_argument(
        "--raw-dataset-dir",
        type=Path,
        default=DEFAULT_RAW_DATASET_DIR,
        help="PTB-XL raw dataset directory (used via src/ecg_loader.py if batch arrays are not cached).",
    )
    parser.add_argument("--use-low-res", action="store_true", help="Use filename_lr (100 Hz) instead of filename_hr (500 Hz).")
    parser.add_argument("--saved-models-dir", type=Path, default=PROJECT_ROOT / "saved_models")
    parser.add_argument("--reports-dir", type=Path, default=PROJECT_ROOT / "reports")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.30)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-test", action="store_true", help="Run an explicitly labelled 12-record small-data pipeline test without inventing strat_fold assignments.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.smoke_test:
        train_cnn_smoke_test(
            metadata_csv=args.metadata_csv,
            processed_dir=args.processed_dir,
            saved_models_dir=args.saved_models_dir,
            reports_dir=args.reports_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            seed=args.seed,
        )
        return

    train_cnn(
        metadata_csv=args.metadata_csv,
        processed_dir=args.processed_dir,
        raw_dataset_dir=args.raw_dataset_dir,
        saved_models_dir=args.saved_models_dir,
        reports_dir=args.reports_dir,
        signals_npy=args.signals_npy,
        use_low_res=args.use_low_res,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        base_channels=args.base_channels,
        dropout=args.dropout,
        threshold=args.threshold,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
