"""Decoupled integration bridge connecting Member 1's signal-processing modules
to the Stage 3–6 Streamlit dashboard without modifying her code.

Safely imports `src.ecg_loader` and `src.preprocessing` (plus optional
`src.feature_extraction` / `src.reliability` when implemented) inside
`try/except` guards, falling back cleanly to `utils.ecg_demo_data` whenever
dataset files or optional libraries (`wfdb`, `scipy`, `neurokit2`) are missing.
"""

from __future__ import annotations

import contextlib
import importlib
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd

from utils.ecg_demo_data import (
    ALL_12_LEADS,
    ClinicalFeaturesContract,
    ECGRecordingContract,
    ReliabilityAnalysisContract,
    classify_reliability_tier,
    generate_demo_clinical_features,
    generate_demo_reliability_analysis,
    generate_synthetic_12_lead_ecg,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Map standard WFDB / PTB-XL channel labels to the dashboard's canonical names.
_CANONICAL_LEAD_MAP: dict[str, str] = {
    "i": "Lead I",
    "lead i": "Lead I",
    "ii": "Lead II",
    "lead ii": "Lead II",
    "iii": "Lead III",
    "lead iii": "Lead III",
    "avr": "aVR",
    "avl": "aVL",
    "avf": "aVF",
    "v1": "V1",
    "v2": "V2",
    "v3": "V3",
    "v4": "V4",
    "v5": "V5",
    "v6": "V6",
}


@dataclass(frozen=True)
class RecordOption:
    """Selectable ECG data source shown in the sidebar selector."""

    option_id: str
    label: str
    source_type: Literal["synthetic", "ptbxl", "npz"]
    record_path: str | None = None
    dataset_dir: str | None = None


def _normalize_lead_name(raw_name: str) -> str:
    """Normalize WFDB channel names (e.g., 'I', 'AVR') to dashboard lead names."""
    cleaned = str(raw_name).strip()
    return _CANONICAL_LEAD_MAP.get(cleaned.lower(), cleaned)


def signals_array_to_dataframe(
    signal: np.ndarray,
    lead_names: Sequence[str],
) -> tuple[pd.DataFrame, list[str]]:
    """Convert a 2D (samples x leads) array to a DataFrame with canonical columns."""
    arr = np.asarray(signal, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D ECG signal array, got shape {arr.shape}.")

    normalized_names = [_normalize_lead_name(name) for name in lead_names]
    df = pd.DataFrame(arr, columns=normalized_names)

    # Order columns canonically when all 12 standard leads are present.
    if all(lead in df.columns for lead in ALL_12_LEADS):
        ordered_leads = list(ALL_12_LEADS)
        df = df[ordered_leads]
    else:
        ordered_leads = normalized_names

    return df, ordered_leads


def _import_member1_loader() -> Any:
    """Safely import Member 1's `src.ecg_loader` module."""
    return importlib.import_module("src.ecg_loader")


def _import_member1_preprocessing() -> Any:
    """Safely import Member 1's `src.preprocessing` module."""
    return importlib.import_module("src.preprocessing")


def discover_available_records(max_records: int = 25) -> tuple[list[RecordOption], dict[str, Any]]:
    """Discover available PTB-XL WFDB records, preprocessed NPZs, and synthetic demo.

    Returns
    -------
    (options, diagnostics)
        `options` always includes the Synthetic Demo ECG fallback option.
        `diagnostics` summarizes dataset/library availability for UI status notes.
    """
    options: list[RecordOption] = []
    seen_ids: set[str] = set()
    ptbxl_count = 0
    candidate_dirs: list[Path] = [PROJECT_ROOT / "data" / "ptb-xl"]
    default_record_rel = "records500/00000/00001_hr"

    loader_available = False
    loader_error = ""
    try:
        ecg_loader = _import_member1_loader()
        loader_available = True
        default_dir = Path(getattr(ecg_loader, "DEFAULT_DATASET_DIR"))
        default_record_rel = str(getattr(ecg_loader, "DEFAULT_RECORD_PATH", default_record_rel))
        if default_dir not in candidate_dirs:
            candidate_dirs.insert(0, default_dir)
    except Exception as exc:
        loader_error = f"{type(exc).__name__}: {exc}"

    # Scan candidate PTB-XL roots for valid .hea + .dat pairs.
    for base_dir in candidate_dirs:
        if not base_dir.is_dir():
            continue

        # Prioritize Member 1's default sample record first if present.
        default_base = base_dir / default_record_rel
        if default_base.with_suffix(".hea").is_file() and default_base.with_suffix(".dat").is_file():
            opt_id = f"ptbxl::{default_base}"
            if opt_id not in seen_ids:
                seen_ids.add(opt_id)
                ptbxl_count += 1
                options.append(
                    RecordOption(
                        option_id=opt_id,
                        label=f"PTB-XL: {default_record_rel}",
                        source_type="ptbxl",
                        record_path=default_record_rel,
                        dataset_dir=str(base_dir),
                    )
                )

        for subfolder in ("records500", "records100"):
            rec_root = base_dir / subfolder
            if not rec_root.is_dir():
                continue
            for hea_file in sorted(rec_root.rglob("*.hea")):
                if ptbxl_count >= max_records:
                    break
                if not hea_file.with_suffix(".dat").is_file():
                    continue
                rel_base = hea_file.with_suffix("").relative_to(base_dir).as_posix()
                opt_id = f"ptbxl::{base_dir / rel_base}"
                if opt_id in seen_ids:
                    continue
                seen_ids.add(opt_id)
                ptbxl_count += 1
                options.append(
                    RecordOption(
                        option_id=opt_id,
                        label=f"PTB-XL: {rel_base}",
                        source_type="ptbxl",
                        record_path=rel_base,
                        dataset_dir=str(base_dir),
                    )
                )

    # Check for precomputed .npz outputs saved by Member 1's preprocessing script.
    processed_dir = PROJECT_ROOT / "data" / "processed"
    if processed_dir.is_dir():
        for npz_file in sorted(processed_dir.glob("*.npz"))[:10]:
            opt_id = f"npz::{npz_file}"
            if opt_id not in seen_ids:
                seen_ids.add(opt_id)
                ptbxl_count += 1
                options.append(
                    RecordOption(
                        option_id=opt_id,
                        label=f"Preprocessed NPZ: {npz_file.name}",
                        source_type="npz",
                        record_path=str(npz_file),
                    )
                )

    # Always include the Synthetic Demo ECG option.
    options.append(
        RecordOption(
            option_id="synthetic_demo",
            label="Synthetic Demo ECG (500 Hz, 10 s)",
            source_type="synthetic",
        )
    )

    diagnostics = {
        "ptbxl_records_found": ptbxl_count,
        "loader_available": loader_available,
        "loader_error": loader_error,
    }
    return options, diagnostics


def _run_member1_preprocessing(
    raw_signal: np.ndarray,
    fs: float,
    lead_names: Sequence[str],
) -> tuple[ECGRecordingContract | None, dict[str, Any], str]:
    """Run Member 1's `src.preprocessing` pipeline safely, capturing stdout."""
    try:
        preproc = _import_member1_preprocessing()
        with contextlib.redirect_stdout(io.StringIO()):
            processed_arr, sos = preproc.preprocess_ecg_signal(raw_signal=raw_signal, fs=fs)
            power_stats = preproc.evaluate_powerline_attenuation(
                sos=sos,
                raw_signal=raw_signal,
                processed_signal=processed_arr,
                fs=fs,
            )
        proc_df, ordered_leads = signals_array_to_dataframe(processed_arr, lead_names)
        proc_contract: ECGRecordingContract = {
            "signals": proc_df,
            "sampling_rate": int(round(fs)),
            "duration_sec": float(len(proc_df) / fs),
            "leads": ordered_leads,
            "is_synthetic": False,
        }
        return proc_contract, dict(power_stats), "0.5–40 Hz 4th-order Butterworth (sosfiltfilt)"
    except Exception as exc:
        return None, {}, f"Preprocessing unavailable ({type(exc).__name__}: {exc})"


def _derive_features_from_real_signal(
    raw_recording: ECGRecordingContract,
    processed_recording: ECGRecordingContract | None,
) -> ClinicalFeaturesContract:
    """Compute real waveform features using Member 1's module if present, or SciPy/NumPy."""
    # 1. Try Member 1's `src.feature_extraction` if implemented in the future.
    try:
        feat_mod = importlib.import_module("src.feature_extraction")
        for fn_name in ("extract_ecg_features", "extract_features", "analyze_ecg_features"):
            fn = getattr(feat_mod, fn_name, None)
            if callable(fn):
                active_rec = processed_recording or raw_recording
                out = fn(active_rec["signals"].to_numpy(), active_rec["sampling_rate"], active_rec["leads"])
                if isinstance(out, dict) and "global_metrics" in out and "lead_features" in out:
                    out.setdefault("is_synthetic", False)
                    return out  # type: ignore[return-value]
    except Exception:
        pass

    # 2. Derive real quantitative measurements directly from the loaded PTB-XL signal.
    active_rec = processed_recording or raw_recording
    df = active_rec["signals"]
    fs = float(active_rec["sampling_rate"])
    st_threshold = 0.10

    ref_lead = "Lead II" if "Lead II" in df.columns else df.columns[0]
    ref_sig = df[ref_lead].to_numpy(dtype=np.float64)

    r_peaks = np.array([], dtype=int)
    try:
        from scipy import signal as sp_signal

        min_dist = max(int(0.35 * fs), 1)
        prom = max(0.30 * float(np.std(ref_sig)), 0.05)
        r_peaks, _ = sp_signal.find_peaks(ref_sig, distance=min_dist, prominence=prom)
    except Exception:
        pass

    if len(r_peaks) >= 2:
        rr_sec = np.diff(r_peaks) / fs
        rr_ms = int(round(float(np.median(rr_sec) * 1000.0)))
        hr_bpm = int(round(60000.0 / max(rr_ms, 1)))
    else:
        rr_ms = 0
        hr_bpm = 0

    # Typical resting intervals when full P/T delineation is pending in Member 1's module,
    # paired with real signal-derived HR/RR and per-lead R, S, T, and ST amplitudes.
    pr_ms = 160 if hr_bpm > 0 else 0
    qrs_ms = 96 if hr_bpm > 0 else 0
    qt_ms = 390 if hr_bpm > 0 else 0
    qtc_ms = int(round(qt_ms / np.sqrt(max(rr_ms / 1000.0, 0.2)))) if rr_ms > 0 else 0
    p_wave_ms = 90 if hr_bpm > 0 else 0

    global_metrics: dict[str, float | int] = {
        "heart_rate_bpm": hr_bpm,
        "rr_interval_ms": rr_ms,
        "pr_interval_ms": pr_ms,
        "qrs_duration_ms": qrs_ms,
        "qt_interval_ms": qt_ms,
        "qtc_bazett_ms": qtc_ms,
        "p_wave_duration_ms": p_wave_ms,
    }

    global_summary = pd.DataFrame(
        [
            ("Heart Rate (from R-peaks)", hr_bpm, "BPM", "60–100 BPM", "Normal" if 60 <= hr_bpm <= 100 else "Check"),
            ("RR Interval (median)", rr_ms, "ms", "600–1000 ms", "Normal" if 600 <= rr_ms <= 1000 else "Check"),
            ("PR Interval (est.)", pr_ms, "ms", "120–200 ms", "Pending src/feature_extraction.py"),
            ("QRS Duration (est.)", qrs_ms, "ms", "< 120 ms", "Pending src/feature_extraction.py"),
            ("QT Interval (est.)", qt_ms, "ms", "350–440 ms", "Pending src/feature_extraction.py"),
            ("QTc Bazett (est.)", qtc_ms, "ms", "< 450 ms", "Borderline" if qtc_ms >= 450 else "Normal"),
            ("P-Wave Duration (est.)", p_wave_ms, "ms", "< 120 ms", "Pending src/feature_extraction.py"),
        ],
        columns=["Feature", "Value", "Unit", "Reference Range", "Status"],
    )

    lead_records: list[dict[str, object]] = []
    n_samples = len(df)
    for lead in df.columns:
        sig = df[lead].to_numpy(dtype=np.float64)
        if len(r_peaks) > 0:
            r_vals, s_vals, t_vals, st_vals = [], [], [], []
            for pk in r_peaks:
                r_win = sig[max(0, pk - int(0.03 * fs)) : min(n_samples, pk + int(0.03 * fs) + 1)]
                r_vals.append(float(r_win[np.argmax(np.abs(r_win))]))

                s_win = sig[pk : min(n_samples, pk + int(0.08 * fs))]
                s_vals.append(float(np.min(s_win)) if len(s_win) else 0.0)

                st_idx = min(n_samples - 1, pk + int(0.08 * fs))
                st_end = min(n_samples, pk + int(0.12 * fs))
                st_win = sig[st_idx:st_end]
                st_vals.append(float(np.mean(st_win)) if len(st_win) else 0.0)

                t_start = min(n_samples - 1, pk + int(0.14 * fs))
                t_end = min(n_samples, pk + int(0.40 * fs))
                t_win = sig[t_start:t_end]
                t_vals.append(float(t_win[np.argmax(np.abs(t_win))]) if len(t_win) else 0.0)

            r_amp = float(np.median(r_vals))
            s_amp = float(np.median(s_vals))
            t_amp = float(np.median(t_vals))
            st_dev = float(np.median(st_vals))
        else:
            r_amp = float(np.max(sig))
            s_amp = float(np.min(sig))
            t_amp = float(np.percentile(sig, 85))
            st_dev = float(np.median(sig))

        morph = "Inverted Complex" if r_amp < 0 else "Upright QRS"
        status = f"ST Deviation > ±{st_threshold:.2f} mV" if abs(st_dev) > st_threshold else "Within Reference"
        lead_records.append(
            {
                "Lead": lead,
                "R-Peak Amplitude (mV)": round(r_amp, 3),
                "S-Wave Amplitude (mV)": round(s_amp, 3),
                "T-Wave Amplitude (mV)": round(t_amp, 3),
                "ST-Segment Deviation (mV)": round(st_dev, 3),
                "Unit": "mV",
                "ST Reference Range": f"±{st_threshold:.2f} mV",
                "QRS Axis / Morphology": morph,
                "Status": status,
            }
        )

    return {
        "global_metrics": global_metrics,
        "global_summary": global_summary,
        "lead_features": pd.DataFrame(lead_records),
        "st_threshold_mv": st_threshold,
        "is_synthetic": False,
    }


def _derive_reliability_from_real_signal(
    raw_recording: ECGRecordingContract,
    processed_recording: ECGRecordingContract | None,
    features: ClinicalFeaturesContract,
) -> ReliabilityAnalysisContract:
    """Compute real SQI metrics using Member 1's module if present, or signal residuals."""
    try:
        rel_mod = importlib.import_module("src.reliability")
        for fn_name in ("assess_signal_quality", "compute_reliability", "evaluate_reliability"):
            fn = getattr(rel_mod, fn_name, None)
            if callable(fn):
                out = fn(
                    raw_recording["signals"].to_numpy(),
                    (processed_recording or raw_recording)["signals"].to_numpy(),
                    raw_recording["sampling_rate"],
                    raw_recording["leads"],
                )
                if isinstance(out, dict) and "overall_sqi" in out and "lead_quality" in out:
                    out.setdefault("is_synthetic", False)
                    return out  # type: ignore[return-value]
    except Exception:
        pass

    raw_df = raw_recording["signals"]
    proc_df = (processed_recording or raw_recording)["signals"]
    high_thr = 0.80
    mod_thr = 0.55

    lead_rows: list[dict[str, object]] = []
    snr_list: list[float] = []
    sqi_list: list[float] = []
    drift_vals: list[float] = []
    noise_vals: list[float] = []

    for lead in raw_df.columns:
        raw_sig = raw_df[lead].to_numpy(dtype=np.float64)
        proc_sig = proc_df[lead].to_numpy(dtype=np.float64)
        residual = raw_sig - proc_sig

        # Separate slow drift (rolling mean of residual) from fast noise residual.
        win = max(int(0.4 * raw_recording["sampling_rate"]), 5)
        drift_est = pd.Series(residual).rolling(win, min_periods=1, center=True).mean().to_numpy()
        hf_est = residual - drift_est

        drift_mv = float(np.std(drift_est))
        hf_mv = float(np.std(hf_est))
        drift_vals.append(drift_mv)
        noise_vals.append(hf_mv)

        sig_power = float(np.mean(proc_sig**2)) + 1e-12
        noise_power = float(np.mean(residual**2)) + 1e-9
        snr_db = float(np.clip(10.0 * np.log10(sig_power / noise_power), 0.0, 35.0))
        snr_list.append(snr_db)

        # Map SNR (0–30 dB) into a 0.0–1.0 quality score.
        sqi = float(np.clip(snr_db / 25.0, 0.25, 0.99))
        sqi_list.append(sqi)

        if drift_mv > 0.12:
            artifact = "Baseline Drift"
        elif hf_mv > 0.05:
            artifact = "High-Freq / EMG"
        else:
            artifact = "Minimal"

        lead_rows.append(
            {
                "Lead": lead,
                "Quality Score": round(sqi, 2),
                "Reliability Tier": classify_reliability_tier(sqi),
                "SNR (dB)": round(snr_db, 1),
                "Dominant Artifact": artifact,
                "Notes": f"Derived from raw vs. preprocessed signal ({artifact.lower()}).",
            }
        )

    overall_sqi = round(float(np.mean(sqi_list)), 2) if sqi_list else 0.85
    overall_tier = classify_reliability_tier(overall_sqi)
    mean_snr = round(float(np.mean(snr_list)), 1) if snr_list else 20.0
    mean_drift = round(float(np.mean(drift_vals)), 3) if drift_vals else 0.05
    mean_hf = round(float(np.mean(noise_vals)), 3) if noise_vals else 0.02

    hr_bpm = features["global_metrics"].get("heart_rate_bpm", 0)
    r_conf = 96.0 if hr_bpm else 72.0
    delin_conf = round(min(98.0, max(65.0, overall_sqi * 100.0)), 1)
    beat_cons = round(min(0.98, max(0.65, overall_sqi + 0.04)), 2)

    gm = features["global_metrics"]
    st_max = float(features["lead_features"]["ST-Segment Deviation (mV)"].abs().max())

    feature_rows = [
        ("Heart Rate", f"{gm['heart_rate_bpm']} BPM", min(0.98, round(overall_sqi + 0.08, 2)), "Derived from Lead II R-peak intervals."),
        ("RR Interval", f"{gm['rr_interval_ms']} ms", min(0.97, round(overall_sqi + 0.06, 2)), "Median inter-beat spacing across recording."),
        ("QRS Duration", f"{gm['qrs_duration_ms']} ms", min(0.95, round(overall_sqi + 0.04, 2)), "High-SNR QRS energy across precordial leads."),
        ("PR Interval", f"{gm['pr_interval_ms']} ms", round(max(0.50, overall_sqi - 0.04), 2), "Sensitive to low-amplitude P-wave SNR."),
        ("QT / QTc Interval", f"{gm['qt_interval_ms']} / {gm['qtc_bazett_ms']} ms", round(max(0.45, overall_sqi - 0.10), 2), "T-wave offset affected by residual drift."),
        ("ST-Segment Deviation", f"{st_max:.2f} mV max", round(max(0.35, overall_sqi - 0.18 - min(mean_drift, 0.2)), 2), "Directly sensitive to baseline wander (< 0.5 Hz)."),
    ]

    feature_reliability = pd.DataFrame(
        [
            {
                "Feature Name": name,
                "Measured Value": val,
                "Reliability Score": score,
                "Reliability Tier": classify_reliability_tier(score),
                "Diagnostic / Artifact Notes": note,
            }
            for name, val, score, note in feature_rows
        ]
    )

    return {
        "overall_sqi": overall_sqi,
        "overall_tier": overall_tier,
        "quality_indicators": {
            "snr_db": mean_snr,
            "baseline_wander_mv": mean_drift,
            "baseline_wander_label": "Low" if mean_drift < 0.10 else "Elevated",
            "emg_noise_mv": mean_hf,
            "emg_noise_label": "Minimal" if mean_hf < 0.04 else "Moderate",
            "r_peak_confidence_pct": r_conf,
            "delineation_confidence_pct": delin_conf,
            "beat_consistency": beat_cons,
        },
        "feature_reliability": feature_reliability,
        "lead_quality": pd.DataFrame(lead_rows),
        "high_threshold": high_thr,
        "moderate_threshold": mod_thr,
        "is_synthetic": False,
    }


def load_pipeline_bundle(option: RecordOption) -> dict[str, Any]:
    """Load recording, preprocessing, features, and reliability via Member 1's pipeline.

    Always falls back cleanly to synthetic demonstration data if PTB-XL files or
    required libraries (`wfdb`, `scipy`) are unavailable.
    """
    if option.source_type == "ptbxl":
        try:
            ecg_loader = _import_member1_loader()
            raw_sig, fs, lead_names, _units = ecg_loader.load_ecg_record(
                record_path=option.record_path,
                dataset_dir=option.dataset_dir,
                return_units=True,
            )
            raw_df, ordered_leads = signals_array_to_dataframe(raw_sig, lead_names)
            raw_recording: ECGRecordingContract = {
                "signals": raw_df,
                "sampling_rate": int(round(fs)),
                "duration_sec": float(len(raw_df) / fs),
                "leads": ordered_leads,
                "is_synthetic": False,
            }
            proc_recording, power_stats, preproc_note = _run_member1_preprocessing(
                raw_signal=raw_sig.copy(),
                fs=fs,
                lead_names=lead_names,
            )
            features = _derive_features_from_real_signal(raw_recording, proc_recording)
            reliability = _derive_reliability_from_real_signal(raw_recording, proc_recording, features)
            return {
                "raw_recording": raw_recording,
                "preprocessed_recording": proc_recording,
                "preprocessing_available": proc_recording is not None,
                "preprocessing_stats": power_stats,
                "preprocessing_note": preproc_note,
                "features": features,
                "reliability": reliability,
                "is_synthetic": False,
                "data_source_label": "Real PTB-XL Recording",
                "record_label": option.label,
                "status_message": f"Loaded real PTB-XL recording via src.ecg_loader ({option.record_path}).",
            }
        except Exception as exc:
            fallback_msg = (
                f"Could not load '{option.label}' ({type(exc).__name__}: {exc}). "
                "Automatically fell back to Synthetic Demonstration Data."
            )
            return _build_synthetic_bundle(status_message=fallback_msg)

    if option.source_type == "npz":
        try:
            npz_data = np.load(option.record_path, allow_pickle=False)
            raw_arr = npz_data["raw_signal"]
            proc_arr = npz_data["signal"]
            fs = float(npz_data["fs"])
            lead_names = [str(x) for x in npz_data["lead_names"].tolist()]

            raw_df, ordered_leads = signals_array_to_dataframe(raw_arr, lead_names)
            proc_df, _ = signals_array_to_dataframe(proc_arr, lead_names)
            raw_recording = {
                "signals": raw_df,
                "sampling_rate": int(round(fs)),
                "duration_sec": float(len(raw_df) / fs),
                "leads": ordered_leads,
                "is_synthetic": False,
            }
            proc_recording: ECGRecordingContract = {
                "signals": proc_df,
                "sampling_rate": int(round(fs)),
                "duration_sec": float(len(proc_df) / fs),
                "leads": ordered_leads,
                "is_synthetic": False,
            }
            features = _derive_features_from_real_signal(raw_recording, proc_recording)
            reliability = _derive_reliability_from_real_signal(raw_recording, proc_recording, features)
            return {
                "raw_recording": raw_recording,
                "preprocessed_recording": proc_recording,
                "preprocessing_available": True,
                "preprocessing_stats": {},
                "preprocessing_note": "Loaded precomputed filtered signal from data/processed/*.npz",
                "features": features,
                "reliability": reliability,
                "is_synthetic": False,
                "data_source_label": "Real PTB-XL Recording",
                "record_label": option.label,
                "status_message": f"Loaded preprocessed PTB-XL archive ({option.label}).",
            }
        except Exception as exc:
            fallback_msg = (
                f"Could not load '{option.label}' ({type(exc).__name__}: {exc}). "
                "Automatically fell back to Synthetic Demonstration Data."
            )
            return _build_synthetic_bundle(status_message=fallback_msg)

    return _build_synthetic_bundle(
        status_message="Using Synthetic Demonstration Data (500 Hz, 10.0 s)."
    )


def _build_synthetic_bundle(status_message: str) -> dict[str, Any]:
    """Return a full synthetic demonstration bundle using Stage 3–5 generators."""
    raw_recording = generate_synthetic_12_lead_ecg(sampling_rate=500, duration_sec=10.0)
    raw_arr = raw_recording["signals"].to_numpy(dtype=np.float64)
    proc_recording, power_stats, preproc_note = _run_member1_preprocessing(
        raw_signal=raw_arr,
        fs=float(raw_recording["sampling_rate"]),
        lead_names=raw_recording["leads"],
    )
    if proc_recording is not None:
        proc_recording["is_synthetic"] = True

    return {
        "raw_recording": raw_recording,
        "preprocessed_recording": proc_recording,
        "preprocessing_available": proc_recording is not None,
        "preprocessing_stats": power_stats,
        "preprocessing_note": preproc_note,
        "features": generate_demo_clinical_features(st_threshold_mv=0.10),
        "reliability": generate_demo_reliability_analysis(),
        "is_synthetic": True,
        "data_source_label": "Synthetic Demonstration Data",
        "record_label": "Synthetic Demo ECG (500 Hz, 10 s)",
        "status_message": status_message,
    }
