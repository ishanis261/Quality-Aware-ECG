"""Run inference with the trained smoke-test 1D CNN on a preprocessed ECG NPZ file."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.cnn_model import load_cnn_checkpoint


DEFAULT_CHECKPOINT = PROJECT_ROOT / "saved_models" / "cnn_model.pt"
DEFAULT_SAMPLE_NPZ = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "multi_record"
    / "00001_hr"
    / "00001_hr_preprocessed.npz"
)


def load_ecg_signal(npz_path: Path) -> np.ndarray:
    """Load and validate a (5000, 12) ECG signal from an NPZ file."""
    if not npz_path.is_file():
        raise FileNotFoundError(f"ECG NPZ file not found: {npz_path}")

    try:
        with np.load(npz_path, allow_pickle=False) as data:
            if "signal" not in data:
                raise ValueError(f"Invalid NPZ file: missing 'signal' array: {npz_path}")
            signal = np.asarray(data["signal"], dtype=np.float32)
    except (OSError, EOFError) as exc:
        raise ValueError(f"Could not read ECG NPZ file '{npz_path}': {exc}") from exc

    if signal.shape != (5000, 12):
        raise ValueError(
            f"Invalid signal shape {signal.shape} in '{npz_path}'. "
            "Expected exactly (5000, 12)."
        )

    if not np.isfinite(signal).all():
        raise ValueError(f"Signal contains NaN or infinite values: {npz_path}")

    # Training converts (5000, 12) to (12, 5000).
    return signal.T


def normalize_per_lead(signal: np.ndarray) -> np.ndarray:
    """Apply the same per-lead normalization used by ECGWaveformDataset."""
    mean = signal.mean(axis=-1, keepdims=True)
    std = signal.std(axis=-1, keepdims=True) + 1e-6
    return (signal - mean) / std


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict PTB-XL diagnostic superclasses for one preprocessed ECG waveform."
    )
    parser.add_argument(
        "npz_file",
        nargs="?",
        type=Path,
        default=DEFAULT_SAMPLE_NPZ,
        help="Path to a preprocessed ECG .npz file containing a (5000, 12) 'signal' array.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="Path to the trained CNN checkpoint.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Probability threshold used to select predicted classes (default: 0.5).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if not 0.0 <= args.threshold <= 1.0:
        print("Error: --threshold must be between 0.0 and 1.0.", file=sys.stderr)
        return 2

    if not args.checkpoint.is_file():
        print(f"Error: model checkpoint not found: {args.checkpoint}", file=sys.stderr)
        return 2

    try:
        signal = load_ecg_signal(args.npz_file)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, info = load_cnn_checkpoint(args.checkpoint, device=device)

        class_names = list(info["class_names"])
        if class_names != ["NORM", "MI", "STTC", "HYP", "CD"]:
            print(
                "Error: checkpoint class list is unexpected: " + ", ".join(class_names),
                file=sys.stderr,
            )
            return 2

        signal = normalize_per_lead(signal)
        input_tensor = torch.from_numpy(signal.copy()).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(input_tensor)
            probabilities = torch.sigmoid(logits).cpu().numpy()[0]
    except (KeyError, RuntimeError, OSError, ValueError) as exc:
        print(f"Error: unable to run model inference: {exc}", file=sys.stderr)
        return 2

    print(f"ECG input: {args.npz_file}")
    print("Predicted probabilities:")
    for class_name, probability in zip(class_names, probabilities):
        print(f"  {class_name}: {probability:.6f}")

    predicted_classes = [
        class_name
        for class_name, probability in zip(class_names, probabilities)
        if float(probability) >= args.threshold
    ]
    if predicted_classes:
        print("Predicted classes:", ", ".join(predicted_classes))
    else:
        print("Predicted classes: none")

    print(f"Threshold: {args.threshold:.2f}")
    print(
        "Note: This is a 12-record smoke-test model and is not suitable "
        "for clinical diagnosis or general medical use."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
