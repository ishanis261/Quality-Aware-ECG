# Quality-Aware 12-Lead ECG Analysis

Research prototype for 12-lead ECG preprocessing, feature extraction, signal-quality assessment, reliability scoring, and reliability-guided cardiac abnormality classification.

> **Research Disclaimer:** This repository is a research-only academic prototype and is not clinically validated. It must not be used for medical diagnosis, treatment decisions, or patient triage. Severe symptoms such as chest pain, severe breathlessness, or fainting require immediate emergency medical attention regardless of model output.

## 1. Problem Statement

Automated 12-lead ECG analysis systems frequently output diagnostic predictions without indicating whether the underlying signal and extracted measurements are reliable. Noise, baseline drift, missing waveforms, and incomplete or uncalibrated scanned ECG images can silently degrade both interval measurements and machine-learning predictions.

## 2. Motivation

In real clinical and research settings, ECG inputs arrive in two very different forms: native digital multi-lead waveforms (e.g., 500 Hz WFDB recordings) and rasterized photographs or PDFs. Treating both identically—or presenting uncalibrated model scores without signal-quality context—creates misleading confidence. This project addresses that gap by pairing multi-label abnormality models with transparent per-lead signal-quality estimates, record-level reliability aggregation, and strict fail-closed validation gates for raster uploads.

## 3. Objectives

- Validate native digital 12-lead ECG recordings against a strict input contract (12 canonical leads, 500 Hz, 5,000 samples / 10 s, finite physical millivolt units).
- Apply reproducible signal preprocessing, waveform delineation, interval extraction, exploratory HRV calculation, and frequency-domain feature extraction.
- Compute transparent, rule-based lead, feature, and record reliability scores in `[0, 1]`.
- Evaluate multi-label classification models (`NORM`, `MI`, `STTC`, `HYP`, `CD`) on patient-isolated PTB-XL folds using both raw waveforms (1D CNN) and tabular ECG features (Random Forest, XGBoost, and reliability-guided XGBoost).
- Provide a clinician-facing five-page Streamlit review workspace with PDF, CSV, JSON, and PNG report exports.
- Enforce fail-closed safety gates on raster ECG images/PDFs so unverified OCR text and rasterized traces are never treated as native digital diagnostic inputs.

## 4. Project Overview

Quality-Aware 12-Lead ECG Analysis combines:

- **Signal & Reliability Pipeline (`src/`):** WFDB loading, zero-phase bandpass filtering, SNR-based lead quality estimation, delineation/interval extraction, frequency-domain and exploratory HRV features, and weighted reliability aggregation.
- **Model Training & Deployment (`models/`, `training/`, `deployment/`):** Patient-stratified training scripts, saved artifacts in `saved_models/`, and artifact-backed inference (`deployment/predict.py`, `deployment/inference_pipeline.py`).
- **Interactive Dashboard & Exports (`app.py`, `ui/`):** Five-page Streamlit workspace (`Dashboard`, `Clinical Summary`, `ECG Analysis`, `Signal Quality`, `Reports`) with strict JSON serialization and downloadable PDF/CSV/JSON/PNG summaries.
- **Image Inspection Pipeline (`ui/ecg_image_loader.py`, `ui/ecg_image_processing.py`, `ui/ecg_printed_report.py`):** Preview rendering, orientation/crop handling, grid and calibration-pulse detection, lead-label OCR, printed-report OCR, and conservative waveform digitization.

## 5. System Architecture

```mermaid
flowchart TD
    A["Input ECG Upload (NPZ / CSV / PTB-XL WFDB)"] --> B["Contract Validation (12 leads, 500 Hz, 5000 samples, mV)"]
    I["Image / PDF Upload (PNG / JPG / JPEG / PDF)"] --> J["Orientation, Grid, Calibration, Lead OCR & Printed OCR"]
    J --> K["Unverified Preview & OCR Report Only (full_signal = None)"]

    B --> C["Preprocessing (0.5-40 Hz 4th-order Butterworth, sosfiltfilt)"]
    C --> D["Signal Quality (SNR heuristic) & Waveform/Interval Extraction"]
    D --> E["183 Tabular Features + Reliability Score (Feature 184)"]
    E --> F["Tabular Models: Random Forest, XGBoost, Reliability-Guided XGBoost"]
    C --> G["1D ResNet-Style CNN (12 x 5000, per-lead z-norm)"]
    D --> H["Reliability Aggregation (30% lead + 70% feature)"]
    F --> L["Qualitative Research Assessment (Streamlit 5-Page UI)"]
    G --> L
    H --> L
    K --> L
    L --> M["Report Exports: PDF, CSV, JSON, PNG (research_only=true)"]
```

## 6. Dataset: PTB-XL

The models were trained and evaluated on the **PTB-XL** 12-lead ECG dataset (`data/ptb-xl/`):

- **Metadata rows:** `21,799` recordings across `18,869` unique patients (`strat_fold` 1–10).
- **Eligible multi-label training/evaluation subset:** `21,388` unique ECG records mapped to the five diagnostic superclasses (`NORM`, `MI`, `STTC`, `HYP`, `CD`).
- **Patient-wise split (zero patient overlap across splits):**
  - Training (folds 1–8): `17,084` records
  - Validation (fold 9): `2,146` records
  - Held-out test (fold 10): `2,158` records
- **Loader preservation:** PTB-XL WFDB physical signals, original lead names, and units are preserved by `src/ecg_loader.py`. The analysis contract requires millivolts; non-mV WFDB units are reported and rejected rather than silently converted or normalized.
- No complete PTB-XL dataset is bundled in version control or downloaded automatically.

## 7. Data Preprocessing

Implemented in `src/preprocessing.py` and `deployment/predict.py`:

- **Digital input contract:** Exactly 12 canonical leads (`I`, `II`, `III`, `AVR`, `AVL`, `AVF`, `V1`–`V6`), `500 Hz`, `5,000` samples (`10 s`), finite physical mV values. Non-conforming inputs are rejected rather than resampled, padded, or silently replaced.
- **Bandpass filtering:** Fourth-order Butterworth bandpass filter (`0.5–40.0 Hz`) implemented in second-order sections (`scipy.signal.sosfiltfilt`, zero-phase) across each lead.
- **CNN normalization:** Transpose to `(12, 5000)` and apply per-lead z-normalization `(x - mean) / (std + 1e-6)` before forward inference.

## 8. ECG Feature Extraction

Implemented in `src/waveform_delineation.py`, `src/interval_extraction.py`, and `src/feature_extraction.py`:

- **Per-lead morphology & amplitude features:** Mean, standard deviation, minimum, maximum, and RMS amplitude in mV.
- **Frequency-domain features:** Dominant frequency, normalized spectral entropy, total spectral power, frequency-band bounds, and PSD resolution metadata.
- **Interval measurements (via NeuroKit2 delineation):** RR, PR, QRS, QT, and QTc (Bazett) intervals plus cardiac axis; reported only when delineation yields valid values (unavailable intervals are never estimated or fabricated).
- **Exploratory HRV features:** Mean RR, SDNN, RMSSD, pNN50, and heart rate. Because recordings are 10 seconds long, HRV metrics are labeled exploratory only and LF/HF ratios are intentionally omitted.
- **Model feature count:** `183` numerical features for baseline tabular models; `184` features for reliability-guided XGBoost (`reliability_score` appended last in stored artifact order).

## 9. Signal Quality Assessment

Implemented in `src/quality_assessment.py`:

- Decomposes each lead into baseline drift (`< 0.5 Hz`), main ECG band (`0.5–30 Hz`, capped at `80%` of Nyquist), and high-frequency noise (`> 30 Hz`) using 2nd-order zero-phase Butterworth filters.
- Computes approximate SNR as `10 * log10(signal_power / (baseline_power + hf_power))`.
- Linearly maps `-5 dB` to `0.0` and `30 dB` to `1.0` (clipped to `[0, 1]`).
- These scores are transparent engineering heuristics—not clinically validated diagnostic thresholds.

## 10. Reliability Calculation

Implemented in `src/reliability.py`:

- **Lead reliability:** Preserves the SNR-derived lead quality score in `[0, 1]`.
- **Feature reliability:** Evaluates per-lead features, exploratory HRV features, and interval features (applying fixed penalties such as `0.25` for suspicious flags and `0.80` for incomplete beats; unavailable measurements remain in the denominator with score `0`).
- **Record reliability score:**
  - `record_reliability_score = 0.30 * mean_lead_reliability + 0.70 * feature_component_score`
  - `feature_component_score = 0.40 * per_lead_feature_mean + 0.20 * hrv_feature_mean + 0.40 * interval_feature_mean`
- Across the full 21,388-record PTB-XL reliability generation pass, record scores ranged from `0.3087` to `0.9731` (see `reports/reliability_pipeline_progress.md`).
- Reliability describes **signal and measurement quality**, not diagnostic confidence or disease probability.

## 11. Deep Learning and Machine Learning Models

All five artifacts are stored in `saved_models/` and loaded cleanly by `deployment/predict.py` (`ECGModelBundle`):

| Model | Artifact | Input | Notes |
| --- | --- | --- | --- |
| 1D CNN (`ECG1DCNN`) | `saved_models/cnn_model.pt` | Raw `(12, 5000)` waveform at 500 Hz | ResNet-style 1D CNN, `use_reliability=false`, default threshold `0.50` per class |
| Random Forest | `saved_models/random_forest.joblib` | 183 tabular features | Multi-label baseline; thresholds from saved report |
| Baseline XGBoost | `saved_models/xgboost_model.joblib` | 183 tabular features | Multi-label baseline; thresholds from saved report |
| Reliability-Guided XGBoost (full) | `saved_models/reliability_guided_xgboost_full.joblib` | 183 tabular features + `reliability_score` | Trained on full 21,388 records; thresholds from saved report |
| Reliability-Guided XGBoost (subset pilot) | `saved_models/reliability_guided_xgboost.joblib` | 183 tabular features + `reliability_score` | Earlier 3,750-record subset pilot preserved for auditability |

All probabilities are native uncalibrated model outputs (`probabilities_calibrated: false`). The clinician-facing dashboard runs the four active readiness-checked models (`cnn`, `random_forest`, `xgboost`, `reliability_guided_xgboost_full`) and presents qualitative pattern flags rather than raw uncalibrated probability scores.

## 12. Model Evaluation

Verified held-out **PTB-XL Fold 10** test metrics (`n = 2,158` records; hyperparameter and threshold tuning used folds 1–8 and fold 9 only). Sources: `reports/ml_model_comparison_report.md`, `reports/reliability_guided_full_model_comparison.md`, and the corresponding `reports/*_report.json` files.

| Model | Macro F1 | Micro F1 | Macro Precision | Macro Recall / Sensitivity | Macro Specificity | Macro AUROC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1D CNN (`1d_cnn`) | 0.7130 | 0.7524 | 0.6537 | 0.7973 | 0.8617 | 0.9134 |
| Random Forest (`random_forest`)* | 0.6458 | 0.6747 | 0.5968 | 0.7061 | 0.8372 | 0.8611 |
| Baseline XGBoost (`xgboost`) | 0.6684 | 0.7021 | 0.6405 | 0.7102 | 0.8558 | 0.8780 |
| Reliability-Guided XGBoost (full) | 0.6708 | 0.7011 | 0.6412 | 0.7113 | 0.8575 | 0.8790 |

\* Archived comparison metric from `reports/random_forest_report.json`. A separately preserved restored baseline (`reports/random_forest_baseline_report.json`) recorded Macro F1 `0.6469`, Micro F1 `0.6743`, and Macro AUROC `0.8593`.

These are **dataset evaluation metrics**, not clinical diagnostic accuracy claims. For the full per-label breakdown (`NORM`, `MI`, `STTC`, `HYP`, `CD`), confusion matrices, and the separate subset pilot (`n = 483` test records), see [SUBMISSION_REPORT.md](SUBMISSION_REPORT.md) and `reports/`.

## 13. Application Workflow

The clinician-facing Streamlit workspace (`app.py` / `ui/dashboard.py`) exposes five pages:

1. **Dashboard:** File upload (`.npz`, `.csv`, `.png`, `.jpg`, `.jpeg`, `.pdf`), orientation/crop preview for images, validation status, top-level clinical review summary, and waveform preview.
2. **Clinical Summary:** Key interval metrics, qualitative abnormality status, recommended next steps, research-only disclaimers, and separate OCR printout values when reviewing an image upload.
3. **ECG Analysis:** Interactive 12-lead waveform viewer (raw/filtered toggle, lead selector, time window), per-lead heart rates, measured intervals, and source image preview (if uploaded).
4. **Signal Quality:** Overall quality band (`High` / `Moderate` / `Low`), record reliability score (for validated digital ECGs only), per-lead reliability bar chart, and missing/incomplete lead tables.
5. **Reports:** Downloadable `PDF`, `CSV`, `JSON`, and `PNG` summaries for validated digital ECG analyses (`research_only: true`). Downloadable reports intentionally omit model classification outputs and focus on measurements, reliability, and warnings.

## 14. Image Processing Limitations

PNG/JPG/JPEG images and single- or multi-page PDFs can be uploaded for preview, page selection, orientation correction, crop control, OCR/embedded-text inspection, grid and calibration-pulse detection, and conservative waveform digitization.

- **Rasterized images are not equivalent to native acquired digital ECG signals.** Resampling a photographed or scanned trace onto a 500-points/s display grid cannot establish native 500 Hz acquisition samples.
- Accordingly, `ui/ecg_image_processing.py` intentionally keeps `full_signal = None`, so **image-derived model inference remains disabled** in the current implementation. No paper speed, gain, sampling rate, duration, lead ordering, or mV units are silently assumed.
- Missing lead labels are never inferred from layout position; unreadable/ambiguous labels remain unconfirmed.
- **OCR-extracted printed measurements and machine interpretations are unverified printout text** and require clinician review.
- For the supplied reference ECG only, the Dashboard may display package extraction artifacts from `ecg_output/` when the uploaded file's SHA-256 matches that sample. Fixed-ROI artifacts are never applied to other uploads.

## 15. Installation Instructions

From the project root in Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Core dependencies (see `requirements.txt` for exact pinned versions): `streamlit`, `torch`, `xgboost`, `scikit-learn`, `numpy`, `pandas`, `scipy`, `neurokit2`, `wfdb`, `opencv-python`, `rapidocr-onnxruntime`, `pypdfium2`, `pillow`, `plotly`, `matplotlib`, `reportlab`, and `joblib`.

## 16. How to Run the Application

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The app accepts:

- **NPZ digital ECG:** Keys `raw_signal` (`5000 × 12`), `fs` (`500`), `lead_names` (canonical 12-lead names), and `units` (`mV` for every lead).
- **CSV digital ECG:** One labeled column per canonical lead and `5,000` rows (with sampling rate provided in the UI).
- **Image / PDF:** `.png`, `.jpg`, `.jpeg`, `.pdf` (preview, OCR inspection, and fail-closed validation only; no automated diagnosis).

To verify a native model handover against a local PTB-XL directory:

```powershell
.\.venv\Scripts\python.exe deployment\validate_handover.py --raw-dataset-dir data\ptb-xl
```

## 17. Research Limitations

- Research-only prototype; **not clinically validated** and must not guide clinical decisions.
- Evaluated solely on **PTB-XL**; no external multi-center validation dataset is included.
- Model probabilities are **uncalibrated** native outputs.
- Per-label performance varies significantly by class (for example, `HYP` has lower F1 and precision than `NORM`, `MI`, `STTC`, and `CD` in the 1D CNN report).
- Signal quality and reliability scores are transparent engineering heuristics, not clinical standards.
- Short 10-second HRV estimates are exploratory only; NeuroKit2 delineation may report unavailable intervals when peaks/waves cannot be validated.
- `ch_PP-OCRv4` (`rapidocr_onnxruntime`) CPU latency can be high (multi-minute) on large full-page images.

## 18. Future Enhancements

- External validation across independent 12-lead ECG cohorts and hardware vendors.
- Post-hoc probability calibration (e.g., temperature scaling or isotonic calibration) evaluated strictly on validation splits.
- Reliability-aware fusion architectures for deep waveform models (currently the 1D CNN has `use_reliability=false`).
- Improved class-imbalance handling and targeted error analysis for lower-support classes such as `HYP`.
- Higher-speed OCR backends and physically calibrated digitization validation before ever permitting automated inference from scanned ECGs.
- Expanded automated UI/image regression coverage (resolving slow CPU OCR timeouts on full synthetic fixtures).

## 19. Related Documentation

- Full academic submission report: [SUBMISSION_REPORT.md](SUBMISSION_REPORT.md)
- Model handover contract: [deployment/HANDOVER.md](deployment/HANDOVER.md)
- Model configuration: [deployment/model_config.json](deployment/model_config.json)
- Evaluation comparison reports: [reports/ml_model_comparison_report.md](reports/ml_model_comparison_report.md), [reports/reliability_guided_full_model_comparison.md](reports/reliability_guided_full_model_comparison.md)
- Reliability generation log: [reports/reliability_pipeline_progress.md](reports/reliability_pipeline_progress.md)