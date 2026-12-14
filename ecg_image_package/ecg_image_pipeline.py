"""
12-lead ECG image digitization and research feature extraction.
Designed initially for the supplied 1536x1024, 3x4 ECG image layout.

Research prototype only. Not a diagnostic device.
The algorithm reconstructs a trace from raster pixels; it cannot recover
information lost through scanning, folds, blur, clipping or low resolution.

Install:
    pip install -r requirements.txt

Run on the supplied image:
    python ecg_image_pipeline.py --input "Abnormal 12-Lead ECG Printout.webp" --out ecg_output

Run on a PDF (first page by default):
    python ecg_image_pipeline.py --input "ecg_scan.pdf" --page 0 --dpi 300 --out ecg_output

Calibration:
    The defaults assume 25 mm/s and 10 mm/mV, with 8 pixels/mm for the supplied
    1536x1024 image. Verify pixels/mm from the grid after any resize or scan.
    Edit LEAD_ROIS if image layout, orientation, crop, or dimensions differ.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from scipy.signal import butter, sosfiltfilt, welch, find_peaks

PAPER_SPEED_MM_S = 25.0
GAIN_MM_MV = 10.0
PIXELS_PER_MM_DEFAULT = 8.0
TARGET_FS = 500.0

# ROIs for the displayed 1536x1024 image. Coordinates: x1,y1,x2,y2.
# Adjust these for every different ECG template. Each box must contain only one
# lead trace and should exclude lead names, printed measurements and borders.
LEAD_ROIS = {
    "I":   (48, 180, 760, 290),   "aVR": (842, 180, 1525, 290),
    "II":  (48, 330, 760, 440),   "aVL": (842, 330, 1525, 440),
    "III": (48, 470, 760, 580),   "aVF": (842, 470, 1525, 580),
    "V1":  (48, 610, 760, 730),   "V4":  (842, 610, 1525, 730),
    "V2":  (48, 750, 760, 870),   "V5":  (842, 750, 1525, 870),
    "V3":  (48, 890, 760, 1015),  "V6":  (842, 890, 1525, 1015),
}

def load_input(path, page=0, dpi=300):
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        try:
            import fitz
        except ImportError as exc:
            raise RuntimeError("For PDF input install PyMuPDF: pip install pymupdf") from exc
        doc = fitz.open(path)
        if page < 0 or page >= len(doc):
            raise ValueError(f"PDF page {page} is outside the document (0 to {len(doc)-1}).")
        pix = doc[page].get_pixmap(matrix=fitz.Matrix(dpi/72, dpi/72), alpha=False)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        if pix.n == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
        else:
            arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        return arr
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return image

def extract_trace(crop):
    """Extract one approximate trace centreline from a lead ROI."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    # ECG trace is dark and mostly neutral; suppress pink/red grid by saturation.
    mask = ((gray < 115) & (hsv[:, :, 1] < 115)).astype(np.uint8)
    h, w = mask.shape
    y = np.full(w, np.nan, dtype=float)
    for x in range(w):
        ys = np.flatnonzero(mask[:, x])
        if len(ys):
            # Median of dark pixels in a column. The overlay is mandatory QC:
            # vertical artifacts/text may still confuse this estimator.
            y[x] = np.median(ys)
    good = np.isfinite(y)
    coverage = float(good.mean())
    if coverage < 0.55:
        raise ValueError(f"Only {coverage:.1%} of columns contain trace candidates; revise ROI/threshold.")
    y = np.interp(np.arange(w), np.flatnonzero(good), y[good])
    y = median_filter(y, size=3)
    return y, mask, coverage

def moving_baseline(y, window):
    window = max(5, int(window) | 1)
    return median_filter(y, size=window)

def quality_metrics(signal, fs):
    """Heuristic quality indicators; SNR is a proxy, not measured reference SNR."""
    x = np.asarray(signal, dtype=float)
    x = x - np.median(x)
    if len(x) < int(fs * 1.5):
        return {"baseline_wander_rms_mV": np.nan, "muscle_band_rms_mV": np.nan,
                "powerline_50Hz_fraction": np.nan, "powerline_60Hz_fraction": np.nan,
                "snr_proxy_db": np.nan, "trace_column_coverage": np.nan,
                "quality_flag": "short_segment"}
    def filt(lo=None, hi=None):
        if lo is not None and hi is not None:
            sos = butter(3, [lo, hi], btype="bandpass", fs=fs, output="sos")
        elif lo is not None:
            sos = butter(3, lo, btype="highpass", fs=fs, output="sos")
        else:
            sos = butter(3, hi, btype="lowpass", fs=fs, output="sos")
        return sosfiltfilt(sos, x)
    baseline = filt(hi=0.5)
    ecg_band = filt(lo=0.5, hi=40)
    muscle = filt(lo=40, hi=min(100, fs/2-1))
    f, p = welch(x, fs=fs, nperseg=min(len(x), max(128, int(fs*2))))
    def band_power(a, b):
        sel = (f >= a) & (f <= b)
        return float(np.trapezoid(p[sel], f[sel])) if sel.sum() >= 2 else 0.0
    total = band_power(0.5, min(100, fs/2-1)) + 1e-12
    p50, p60 = band_power(49, 51), band_power(59, 61)
    signal_power = float(np.mean(ecg_band**2)) + 1e-12
    noise_power = float(np.mean(baseline**2) + np.mean(muscle**2)) + 1e-12
    snr = 10*np.log10(signal_power/noise_power)
    # Do not claim true SNR: clean reference signal is not available.
    if snr >= 10 and np.sqrt(np.mean(baseline**2)) < 0.15:
        flag = "heuristic_good"
    elif snr >= 3:
        flag = "heuristic_moderate"
    else:
        flag = "heuristic_poor"
    return {
        "baseline_wander_rms_mV": float(np.sqrt(np.mean(baseline**2))),
        "muscle_band_rms_mV": float(np.sqrt(np.mean(muscle**2))),
        "powerline_50Hz_fraction": float(p50/total),
        "powerline_60Hz_fraction": float(p60/total),
        "snr_proxy_db": float(snr),
        "quality_flag": flag
    }

def delineate(signal, fs):
    """Return R/R-interval estimates and explicit status for unavailable landmarks."""
    result = {"analysis_status": "attempted", "measurement_reliability": "low_unverified_image_calibration",
              "measurement_reliability_reason": "Image-derived time and voltage use assumed paper speed, gain, and pixels/mm; calibration is not physically verified.",
              "P_wave_status": "unavailable", "QRS_status": "unavailable",
              "T_wave_status": "unavailable", "PR_interval_status": "unavailable",
              "QRS_duration_status": "unavailable", "QT_interval_status": "unavailable",
              "QTc_status": "unavailable", "ST_status": "unavailable"}
    result.update({
        "P_peak_amplitude_mV_est": np.nan, "R_peak_amplitude_mV_est": np.nan,
        "Q_peak_amplitude_mV_est": np.nan, "S_peak_amplitude_mV_est": np.nan,
        "T_peak_amplitude_mV_est": np.nan, "P_duration_ms_est": np.nan,
        "T_duration_ms_est": np.nan, "PR_interval_ms_est": np.nan,
        "QRS_duration_ms_est": np.nan, "QT_interval_ms_est": np.nan,
        "QTc_Bazett_ms_est": np.nan, "ST_Jplus60_mV_est": np.nan,
        "RR_mean_ms": np.nan, "RR_SD_ms": np.nan, "HR_from_RR_bpm": np.nan,
        "R_peak_status": "unavailable", "PQRST_delineation_status": "unavailable",
    })
    try:
        import neurokit2 as nk
    except ImportError:
        result["analysis_status"] = "NeuroKit2_not_installed"
        result["landmark_unavailable_reason"] = "Install NeuroKit2 to attempt waveform delineation."
        return result
    try:
        cleaned = nk.ecg_clean(signal, sampling_rate=fs, method="neurokit")
        _, info = nk.ecg_peaks(cleaned, sampling_rate=fs)
        rpeaks = np.asarray(info.get("ECG_R_Peaks", []), dtype=int)
        result["detected_beats"] = int(len(rpeaks))
        if len(rpeaks) >= 2:
            rr = np.diff(rpeaks)/fs
            result["RR_mean_ms"] = float(np.mean(rr)*1000)
            result["RR_SD_ms"] = float(np.std(rr, ddof=1)*1000) if len(rr)>1 else np.nan
            result["HR_from_RR_bpm"] = float(60/np.mean(rr))
        else:
            result.update({"RR_mean_ms": np.nan, "RR_SD_ms": np.nan, "HR_from_RR_bpm": np.nan})
        result["RR_status"] = "estimated" if len(rpeaks) >= 2 else "unavailable_fewer_than_two_R_peaks"
        result["HR_status"] = result["RR_status"]
        # Retain real R detections and RR metrics even when this short image strip
        # is too short for NeuroKit2's P/QRS/T segmentation windows.
        result["R_peak_samples"] = json.dumps(rpeaks.tolist())
        result["R_peak_times_s"] = json.dumps((rpeaks / fs).tolist())
        result["R_peak_amplitudes_mV_est"] = json.dumps(cleaned[rpeaks].astype(float).tolist())
        result["R_peak_amplitude_mV_est"] = float(np.nanmedian(cleaned[rpeaks])) if len(rpeaks) else np.nan
        result["R_peak_status"] = "detected_estimate" if len(rpeaks) else "unavailable"
        try:
            _, waves = nk.ecg_delineate(cleaned, rpeaks, sampling_rate=fs, method="dwt")
        except ValueError as exc:
            if "too small to be segmented" not in str(exc):
                raise
            result.update({
                "analysis_status": "partial_RR_only",
                "landmark_unavailable_reason": "Strip is too short for reliable P/QRS/T delineation.",
                "PQRST_delineation_status": "unavailable_short_segment",
            })
            return result
        def indices(key):
            a = np.asarray(waves.get(key, []), dtype=float)
            return a[np.isfinite(a)].astype(int)
        def amp(key):
            ix = indices(key)
            ix = ix[(ix >= 0) & (ix < len(cleaned))]
            return float(np.nanmedian(cleaned[ix])) if len(ix) else np.nan
        result["P_peak_amplitude_mV_est"] = amp("ECG_P_Peaks")
        result["Q_peak_amplitude_mV_est"] = amp("ECG_Q_Peaks")
        result["R_peak_amplitude_mV_est"] = amp("ECG_R_Peaks")
        result["S_peak_amplitude_mV_est"] = amp("ECG_S_Peaks")
        result["T_peak_amplitude_mV_est"] = amp("ECG_T_Peaks")
        def interval(start, end):
            a, b = indices(start), indices(end)
            n = min(len(a), len(b))
            vals = (b[:n]-a[:n])/fs*1000 if n else np.array([])
            vals = vals[vals > 0]
            return float(np.median(vals)) if len(vals) else np.nan
        result["PR_interval_ms_est"] = interval("ECG_P_Onsets", "ECG_R_Onsets")
        result["P_duration_ms_est"] = interval("ECG_P_Onsets", "ECG_P_Offsets")
        result["QRS_duration_ms_est"] = interval("ECG_R_Onsets", "ECG_R_Offsets")
        result["QT_interval_ms_est"] = interval("ECG_R_Onsets", "ECG_T_Offsets")
        result["T_duration_ms_est"] = interval("ECG_T_Onsets", "ECG_T_Offsets")
        if np.isfinite(result["QT_interval_ms_est"]) and np.isfinite(result.get("RR_mean_ms", np.nan)):
            qt = result["QT_interval_ms_est"]/1000
            rr_s = result["RR_mean_ms"]/1000
            result["QTc_Bazett_ms_est"] = float(qt/math.sqrt(rr_s)*1000) if rr_s > 0 else np.nan
        else:
            result["QTc_Bazett_ms_est"] = np.nan
        # Approximate J+60 ms ST value relative to a local pre-QRS baseline.
        j_offsets, p_offsets, qrs_onsets = (indices("ECG_R_Offsets"),
                                             indices("ECG_P_Offsets"),
                                             indices("ECG_R_Onsets"))
        st_vals = []
        for j in j_offsets:
            k = int(j + round(0.060*fs))
            prev_qrs = qrs_onsets[qrs_onsets < j]
            prev_p = p_offsets[p_offsets < (prev_qrs[-1] if len(prev_qrs) else j)]
            if k >= len(cleaned) or not len(prev_qrs) or not len(prev_p):
                continue
            a = int(prev_p[-1] + .02*fs)
            b = int(prev_qrs[-1] - .02*fs)
            if b-a >= 3:
                st_vals.append(float(cleaned[k] - np.median(cleaned[a:b])))
        result["ST_Jplus60_mV_est"] = float(np.median(st_vals)) if st_vals else np.nan
        result["analysis_status"] = "completed_with_estimates"
        result["PQRST_delineation_status"] = "completed_estimates"
        for name, value_name in (
            ("P_wave_status", "P_peak_amplitude_mV_est"),
            ("T_wave_status", "T_peak_amplitude_mV_est"),
            ("PR_interval_status", "PR_interval_ms_est"),
            ("QRS_duration_status", "QRS_duration_ms_est"),
            ("QT_interval_status", "QT_interval_ms_est"),
            ("QTc_status", "QTc_Bazett_ms_est"),
            ("ST_status", "ST_Jplus60_mV_est"),
        ):
            result[name] = "estimated_low_reliability" if np.isfinite(result[value_name]) else "unavailable"
    except Exception as exc:
        result["analysis_status"] = "delineation_failed"
        result["error"] = str(exc)
        result["landmark_unavailable_reason"] = "Waveform landmarks could not be reliably delineated."
    return result

def main():
    ap = argparse.ArgumentParser(description="Digitize a 12-lead ECG image for research.")
    ap.add_argument("--input", required=True, help="ECG image or PDF")
    ap.add_argument("--out", default="ecg_output")
    ap.add_argument("--page", type=int, default=0, help="Zero-based PDF page")
    ap.add_argument("--dpi", type=int, default=300, help="PDF rendering DPI")
    ap.add_argument("--pixels-per-mm", type=float, default=PIXELS_PER_MM_DEFAULT)
    ap.add_argument("--paper-speed", type=float, default=PAPER_SPEED_MM_S)
    ap.add_argument("--gain", type=float, default=GAIN_MM_MV)
    ap.add_argument("--duration-sec", type=float, default=None,
                    help="Override duration per lead segment only if known from the source.")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    image = load_input(args.input, args.page, args.dpi)
    h, w = image.shape[:2]
    if (w, h) != (1536, 1024):
        print(f"WARNING: image is {w}x{h}; supplied-image ROIs may not align. Resize/crop or edit LEAD_ROIS.")
    all_features, all_quality = [], []
    for lead, (x1,y1,x2,y2) in LEAD_ROIS.items():
        if x2 > w or y2 > h:
            raise ValueError(f"ROI for {lead} exceeds image dimensions. Edit LEAD_ROIS.")
        crop = image[y1:y2, x1:x2]
        ypix, mask, coverage = extract_trace(crop)
        duration = args.duration_sec or (len(ypix)/(args.pixels_per_mm*args.paper_speed))
        fs_native = len(ypix)/duration
        baseline = moving_baseline(ypix, fs_native*0.6)
        # 1 mV = gain(mm/mV) * pixels/mm
        sig_native = (baseline-ypix)/(args.pixels_per_mm*args.gain)
        t_native = np.arange(len(sig_native))/fs_native
        t_new = np.arange(0, duration, 1/TARGET_FS)
        signal = np.interp(t_new, t_native, sig_native)
        pd.DataFrame({"time_s": t_new, "voltage_mV": signal}).to_csv(out/f"{lead}_signal.csv", index=False)
        overlay = crop.copy()
        for x, y in enumerate(ypix.astype(int)):
            cv2.circle(overlay, (x, y), 1, (255, 0, 0), -1)
        cv2.imwrite(str(out/f"{lead}_overlay.png"), overlay)
        cv2.imwrite(str(out/f"{lead}_mask.png"), mask*255)
        q = quality_metrics(signal, TARGET_FS)
        q["trace_column_coverage"] = coverage
        q["lead"] = lead
        f = delineate(signal, TARGET_FS)
        f.update({"lead": lead, "segment_duration_s": float(duration),
                  "sampling_rate_hz": TARGET_FS, "native_sampling_rate_hz": fs_native,
                  "pixels_per_mm_assumed": args.pixels_per_mm,
                  "paper_speed_mm_s": args.paper_speed, "gain_mm_mV": args.gain})
        all_quality.append(q)
        all_features.append(f)
    pd.DataFrame(all_features).to_csv(out/"lead_features.csv", index=False)
    pd.DataFrame(all_quality).to_csv(out/"lead_quality.csv", index=False)
    summary = {
        "input": str(args.input), "image_dimensions_px": [w,h],
        "input_sha256": hashlib.sha256(Path(args.input).read_bytes()).hexdigest(),
        "calibration": {"paper_speed_mm_s": args.paper_speed, "gain_mm_mV": args.gain,
                        "pixels_per_mm_assumed": args.pixels_per_mm,
                        "target_sampling_rate_hz": TARGET_FS},
        "lead_features": all_features, "lead_quality": all_quality,
        "important_limitations": [
            "Fixed lead ROIs are configured only for the supplied 1536x1024 3x4 layout.",
            "Pixels/mm must be verified from the grid; resizing changes calibration.",
            "The x-axis samples are pixels, not original ADC samples; resampling to 500 Hz does not create lost information.",
            "Image-derived P/QRS/T delineation and intervals are estimates and require reference validation.",
            "SNR is a heuristic proxy because a clean reference waveform is unavailable.",
            "ST level and cardiac axis require careful clinical-grade validation; no diagnosis is generated."
        ]
    }
    with open(out/"ecg_features.json", "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2, allow_nan=True)
    print(f"Finished. Outputs saved to: {out.resolve()}")
    print("MANDATORY: inspect all *_overlay.png images and reject incorrect traces before using measurements.")

if __name__ == "__main__":
    main()
