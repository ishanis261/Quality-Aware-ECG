# Quality-Aware 12-Lead ECG Analysis — Academic Submission Report

> **Important Notice:** This document describes a **research-only academic prototype**. It is not clinically validated and must not be used for diagnosis, screening, triage, or medical decision-making. All quantitative results below are taken directly from verified project evaluation reports in `reports/` and recorded test runs in this workspace.


## 1. Abstract

Automated 12-lead electrocardiogram (ECG) classifiers rarely communicate whether the underlying signal and extracted measurements are reliable enough to interpret. This project presents **Quality-Aware 12-Lead ECG Analysis**, a research prototype combining signal preprocessing, NeuroKit2-based interval and morphology extraction, heuristic SNR-based lead quality assessment, weighted reliability scoring, multi-label cardiac abnormality classification, and a five-page Streamlit review dashboard.

Models were trained and evaluated on the patient-stratified **PTB-XL** dataset (`21,388` eligible multi-label recordings across `5` diagnostic superclasses: `NORM`, `MI`, `STTC`, `HYP`, `CD`; zero patient overlap across splits). On the untouched **Fold-10** held-out test set (`n = 2,158`), the 1D ResNet-style CNN achieved **Macro F1 = 0.7130** and **Macro AUROC = 0.9134**, compared with **0.6458 / 0.8611** for Random Forest, **0.6684 / 0.8780** for baseline XGBoost, and **0.6708 / 0.8790** for full reliability-guided XGBoost. Across Phases 3–4, `186` automated tests (+`3` subtests) passed with `0` assertion failures. For rasterized ECG images and PDFs, automated model inference remains deliberately **disabled** (`full_signal = None`), while OCR-extracted printed text is labeled unverified and requires clinician review.

## 2. Introduction

The standard 12-lead ECG captures cardiac electrical activity across limb and precordial leads (`I`, `II`, `III`, `AVR`, `AVL`, `AVF`, `V1`–`V6`). While deep learning and gradient-boosted models can classify multi-label diagnostic patterns on curated digital datasets, real-world inputs vary widely in noise, baseline wander, delineation completeness, and input format.

This project implements an end-to-end research pipeline that:

1. Strictly validates native digital 12-lead waveforms before executing feature extraction or model inference.
2. Quantifies per-lead signal quality and aggregates lead and feature reliability into a transparent `[0, 1]` record reliability score.
3. Evaluates waveform-based (`1D CNN`) and tabular (`Random Forest`, `XGBoost`, `Reliability-Guided XGBoost`) multi-label classifiers under patient-wise PTB-XL splits.
4. Delivers a clinician-facing Streamlit workspace with qualitative pattern flags, reliability context, downloadable exports (`PDF`, `CSV`, `JSON`, `PNG`), and fail-closed handling for raster ECG uploads.

## 3. Problem Statement

Conventional ECG classification pipelines face three practical gaps:

- **Silent quality degradation:** Baseline drift, high-frequency noise, or missing waveform landmarks degrade extracted features and downstream predictions without surfacing warning context.
- **Over-interpretation of uncalibrated outputs:** Presenting raw model probabilities as calibrated diagnostic confidence risks misrepresenting research prototype outputs.
- **Unsafe conflation of image and digital inputs:** Photographed or scanned ECG printouts lack native 500 Hz acquisition samples, verified physical scaling, and guaranteed lead alignment. Treating rasterized images as equivalent to native digital waveforms risks fabricated or invalid inference.

---

## 4. Objectives

1. Enforce a strict digital 12-lead ECG contract (`12` canonical leads, `500 Hz`, `5,000` samples / `10 s`, finite physical mV units) with zero silent resampling, padding, or unit guessing.
2. Implement reproducible bandpass preprocessing, morphology/frequency feature extraction, NeuroKit2 delineation/interval extraction, and exploratory HRV calculation.
3. Build a transparent, rule-based lead/feature/record reliability scoring pipeline keeping missing measurements in the denominator.
4. Train, tune (folds 1–8 and fold 9 only), and evaluate multi-label models on the untouched PTB-XL fold-10 test set (`NORM`, `MI`, `STTC`, `HYP`, `CD`).
5. Implement a five-page Streamlit review dashboard with consistent reporting and research-only disclaimers.
6. Ensure raster ECG uploads preserve previews, keep OCR measurements marked unverified, and never enter automated model inference.

---

## 5. Motivation and Project Context

*(Grounded strictly in project documentation and repository artifacts; external literature citations are intentionally omitted because no bibliography is bundled in the repository.)*

The project motivation stems directly from the engineering requirements documented in `README.md`, `deployment/HANDOVER.md`, and `reports/reliability_pipeline_progress.md`:

- **Auditability:** Missing or failed waveform measurements are preserved as unavailable rather than silently imputed or fabricated.
- **Patient-level isolation:** Training, validation, and testing strictly respect PTB-XL's `strat_fold` assignment with zero patient overlap across splits.
- **Transparency over opacity:** Signal quality scores use documented Butterworth band-energy SNR heuristics, reliability scores use fixed linear weights, model probabilities are explicitly marked `probabilities_calibrated: false`, and evaluation metrics are explicitly distinguished from clinical accuracy claims.
- **Fail-closed safety for printouts:** Scanned ECG images undergo layout, grid, calibration-pulse, and OCR inspection only, preventing unsupported automated diagnosis.

---

## 6. Proposed Methodology

```mermaid
flowchart TD
    A["Native Digital ECG (NPZ / CSV / PTB-XL WFDB)"] --> B["Strict Input Contract Validation (5000 x 12, 500 Hz, mV)"]
    R["Raster ECG Upload (PNG / JPG / JPEG / PDF)"] --> S["Orientation, Crop, Pink-Grid & Calibration Detection"]
    S --> T["Lead-Label OCR & Printed-Report OCR"]
    T --> U["Preview & Unverified OCR Display Only (full_signal = None)"]

    B --> C["Zero-Phase Bandpass Filter (0.5-40 Hz, 4th-order Butterworth)"]
    C --> D["Lead Quality Assessment (SNR Heuristic, -5 to 30 dB)"]
    C --> E["Waveform Delineation & Interval Extraction (NeuroKit2)"]
    E --> F["183 Tabular Features (Morphology, Frequency, Intervals, HRV)"]
    D --> G["Weighted Reliability Aggregation (0.30 lead + 0.70 feature)"]
    E --> G
    F --> H["Tabular Classifiers: RF, XGBoost"]
    F --> I["Reliability-Guided XGBoost (183 features + reliability_score)"]
    G --> I
    C --> J["1D ResNet-Style CNN (12 x 5000, per-lead z-norm)"]
    H --> K["5-Page Streamlit Review Dashboard"]
    I --> K
    J --> K
    G --> K
    U --> K
    K --> L["Exports: PDF, CSV, JSON, PNG (research_only=true)"]
```

---

## 7. Dataset Description

Data source: **PTB-XL** (`data/ptb-xl/`), verified directly against `data/ptb-xl/ptbxl_database.csv` and `reports/reliability_pipeline_progress.md`:

- **Full metadata table:** `21,799` recordings from `18,869` unique patients across official folds `1–10` (per-fold counts range from `2,173` to `2,198`).
- **Eligible multi-label records used for training/evaluation:** `21,388` unique ECG records mapped to the five diagnostic superclasses (`411` metadata rows were excluded because none of their `scp_codes` maps to these five superclasses in `scp_statements.csv`; see `reports/cnn_verification/excluded_records.csv`):
  - `NORM` (normal ECG)
  - `MI` (myocardial infarction)
  - `STTC` (ST/T change)
  - `HYP` (hypertrophy)
  - `CD` (conduction disturbance)
- **Official patient-stratified split (`0` patient overlap across splits):**
  - Training (folds 1–8): `17,084` records
  - Validation (fold 9): `2,146` records
  - Held-out test (fold 10): `2,158` records
- **Fold-10 label support (`n = 2,158`, from `reports/1d_cnn_per_label_metrics.csv`):**
  - `NORM`: `963` positive / `1,195` negative
  - `MI`: `550` positive / `1,608` negative
  - `STTC`: `521` positive / `1,637` negative
  - `HYP`: `262` positive / `1,896` negative
  - `CD`: `496` positive / `1,662` negative
- **Subset pilot note:** An earlier reliability-guided pilot (`reports/reliability_guided_report.json`) covered `3,750` records (`train = 2,811`, `val = 456`, `test = 483`) before full `21,388`-record reliability generation completed.

---

## 8. Preprocessing Pipeline

Implemented in `src/preprocessing.py` and mirrored identically in `deployment/predict.py`:

1. **Input validation:** Verifies 2D array shape `(5000, 12)`, `fs = 500.0 Hz`, canonical 12-lead ordering, finite numerical values, and millivolt (`mV`) units.
2. **Bandpass filtering:** Fourth-order Butterworth bandpass filter (`0.5–40.0 Hz`) in second-order sections (`scipy.signal.butter(..., output="sos")`) applied via zero-phase filtering (`scipy.signal.sosfiltfilt`) to avoid phase distortion.
3. **CNN input preparation:** Transposes filtered `(5000, 12)` waveforms to `(12, 5000)` and applies per-lead z-normalization:
   $$x_{\text{norm}} = \frac{x - \mu_{\text{lead}}}{\sigma_{\text{lead}} + 10^{-6}}$$

---

## 9. Feature Extraction

Implemented in `src/waveform_delineation.py`, `src/interval_extraction.py`, and `src/feature_extraction.py`:

- **Amplitude / morphology features (per lead):** Mean, standard deviation, minimum, maximum, and RMS amplitude (`mV`).
- **Frequency-domain features (per lead):** Dominant frequency (`Hz`), normalized spectral entropy, total spectral power (`mV²`), power-band limits, and PSD resolution metadata.
- **Clinical intervals (NeuroKit2 delineation):** RR interval, PR interval, QRS duration, QT interval, QTc (Bazett), and cardiac axis. Intervals are reported only when delineation validates them; missing values remain `NaN` / unavailable.
- **Exploratory HRV features:** Mean RR, SDNN, RMSSD, pNN50, and heart rate. Because recordings are 10 seconds long, HRV values are explicitly marked exploratory and LF/HF ratios are omitted.
- **Feature dimensionality:** `183` numerical features for baseline Random Forest and XGBoost; `184` features for reliability-guided XGBoost with `reliability_score` appended in the exact column order stored inside the model artifact.
- Full extraction status (`reports/reliability_pipeline_progress.md`): `21,388` processed records, `0` failures, `0` duplicate ECG IDs.

---

## 10. Reliability Assessment

### 10.1 Lead Signal Quality (`src/quality_assessment.py`)

Each lead is decomposed using 2nd-order zero-phase Butterworth filters:

- Baseline drift band: `< 0.5 Hz`
- Main ECG signal band: `0.5–30.0 Hz` (capped at `0.8 × Nyquist` for lower sampling rates)
- High-frequency noise band: `> 30.0 Hz`

Approximate SNR is computed as `10 * log10(signal_power / (baseline_power + hf_power))` and linearly mapped from `[-5 dB, 30 dB]` to `[0.0, 1.0]` with clipping.

### 10.2 Weighted Record Reliability (`src/reliability.py`)

Missing measurements remain in the score denominator (`0.0`). Suspicious flags apply a `0.25` factor; incomplete beats apply a `0.80` factor.

$$\text{Feature Composite} = 0.40 \cdot \bar{r}_{\text{per-lead}} + 0.20 \cdot \bar{r}_{\text{HRV}} + 0.40 \cdot \bar{r}_{\text{interval}}$$

$$\text{Record Reliability} = 0.30 \cdot \bar{r}_{\text{lead}} + 0.70 \cdot \text{Feature Composite}$$

Across all `21,388` eligible PTB-XL records (`reports/reliability_pipeline_progress.md`), committed record reliability scores spanned **`0.3087` to `0.9731`** (`0` failures; lead/feature scores within `[0.0, 1.0]`). Reliability quantifies **signal and measurement quality only**, not diagnostic certainty or cardiac health.

---

## 11. Model Architecture

### 11.1 1D ResNet-Style CNN (`models/cnn_model.py`, `saved_models/cnn_model.pt`)

- Input: `(B, 12, 5000)` per-lead normalized filtered waveforms.
- Stem: `Conv1d(12 -> 32, k=15, s=2, p=7)` + `BatchNorm1d` + `GELU` + `MaxPool1d(k=3, s=2, p=1)`.
- Four residual blocks (`ResidualConvBlock1D`, two conv layers + BN + GELU + dropout + projection shortcut when shape changes):
  - Stage 1: `32 -> 32`, `k=9`, `s=1`
  - Stage 2: `32 -> 64`, `k=7`, `s=2`
  - Stage 3: `64 -> 128`, `k=5`, `s=2`
  - Stage 4: `128 -> 128`, `k=3`, `s=2`
- Global pooling: concatenated `AdaptiveAvgPool1d(1)` and `AdaptiveMaxPool1d(1)` (`256` features).
- Classifier head: `Linear(256 -> 128)` + `GELU` + `Dropout(0.30)` + `Linear(128 -> 5)` logits.
- Checkpoint has **`350,661` parameters**, uses `use_reliability=false`, and uses default threshold `0.50` per class (explicitly documented in `deployment/model_config.json`; threshold was not serialized inside the checkpoint).

### 11.2 Tabular Multi-Label Models (`saved_models/*.joblib`)

| Model | Artifact | Hyperparameters (selected on folds 1–8 & 9) | Per-Class Thresholds (`NORM, MI, STTC, HYP, CD`) |
| --- | --- | --- | --- |
| Random Forest | `random_forest.joblib` | `n_estimators=300, max_depth=18, min_samples_split=4, min_samples_leaf=2` | `0.46, 0.36, 0.34, 0.28, 0.32` |
| Baseline XGBoost | `xgboost_model.joblib` | `n_estimators=500, max_depth=4, lr=0.05, subsample=0.9, colsample=0.9` | `0.40, 0.50, 0.62, 0.52, 0.58` |
| Reliability-Guided XGBoost (full) | `reliability_guided_xgboost_full.joblib` | `n_estimators=400, max_depth=6, lr=0.05, subsample=0.85, colsample=0.85` | `0.46, 0.38, 0.46, 0.46, 0.52` |

All model outputs are native uncalibrated scores (`probabilities_calibrated: false`).

---

## 12. Experimental Setup

- **Runtime environment (verified):** Windows, Python `3.11.5`, `.venv`, PyTorch `2.15.0`, XGBoost `3.2.0`, scikit-learn `1.9.1`, NeuroKit2 `0.3.0`, SciPy `1.17.1`, Streamlit `1.67.0`, OpenCV `4.14.0`, `rapidocr-onnxruntime 1.4.4`.
- **Evaluation protocol:** Patient-wise split (`17,084` train / `2,146` val / `2,158` test; zero patient overlap). Hyperparameters and decision thresholds were tuned strictly on training (folds 1–8) and validation (fold 9) splits; fold 10 was evaluated once.
- **CNN training log (`reports/cnn_training_report.json`):** Trained for `10` epochs on CPU; best validation Macro F1 was `0.7223` (epoch 8, val Macro AUROC `0.9163`); fold-10 test loss was `0.5653`.
- **Software verification (Phases 3–5):**
  - `186` tests passed (+`3` subtests), `0` assertion failures (`3` heavy OCR tests hit the 5-minute individual cap; `5` `test_ecg_image_loader.py` methods remain unrun in `.venv`; `tests/test_data_loader.py` is empty at `0` bytes).
  - Phase 5 read-only audit confirmed `AppTest` startup with `0` exceptions, all `5` dashboard pages rendering cleanly, `ECGModelBundle` loading with `UNAVAILABLE_MODELS: {}`, and all `4` downloadable export formats functioning.

---

## 13. Results and Discussion

### 13.1 Held-Out PTB-XL Fold-10 Dataset Evaluation (`n = 2,158`)

*(Dataset evaluation metrics — not individual clinical accuracy claims.)*

| Model | Macro F1 | Micro F1 | Macro Precision | Macro Recall / Sensitivity | Macro Specificity | Macro AUROC | Exact-Match Acc. | Hamming Loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1D CNN (`1d_cnn`) | **0.7130** | **0.7524** | **0.6537** | **0.7973** | **0.8617** | **0.9134** | **0.5287** | **0.1425** |
| Random Forest (`random_forest`)* | 0.6458 | 0.6747 | 0.5968 | 0.7061 | 0.8372 | 0.8611 | 0.4592 | 0.1837 |
| Baseline XGBoost (`xgboost`) | 0.6684 | 0.7021 | 0.6405 | 0.7102 | 0.8558 | 0.8780 | 0.4856 | 0.1646 |
| Reliability-Guided XGBoost (full) | 0.6708 | 0.7011 | 0.6412 | 0.7113 | 0.8575 | 0.8790 | 0.4810 | 0.1652 |

\* Primary archived comparison report (`reports/random_forest_report.json`). A separately preserved restored baseline (`reports/random_forest_baseline_report.json`) recorded Macro F1 `0.6469`, Micro F1 `0.6743`, and Macro AUROC `0.8593`.

*(Note: The earlier 3,750-record subset pilot `reports/reliability_guided_report.json`, evaluated on `n = 483` test records with fixed `0.50` thresholds, recorded Macro F1 `0.5787`, Micro F1 `0.6580`, and Macro AUROC `0.8531`. It is not directly comparable to the full `2,158`-record fold-10 table above.)*

### 13.2 Per-Label Fold-10 Performance (`1D CNN`, `reports/1d_cnn_per_label_metrics.csv`)

| Class | Support (+) | F1 | Precision | Sensitivity | Specificity | AUROC | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `NORM` | 963 | 0.8554 | 0.7806 | 0.9460 | 0.7858 | 0.9432 | 939 | 256 | 52 | 911 |
| `MI` | 550 | 0.7602 | 0.7431 | 0.7782 | 0.9080 | 0.9288 | 1460 | 148 | 122 | 428 |
| `STTC` | 521 | 0.7611 | 0.7061 | 0.8253 | 0.8907 | 0.9356 | 1458 | 179 | 91 | 430 |
| `HYP` | 262 | 0.4252 | 0.3240 | 0.6183 | 0.8217 | 0.8284 | 1558 | 338 | 100 | 162 |
| `CD` | 496 | 0.7632 | 0.7148 | 0.8185 | 0.9025 | 0.9310 | 1500 | 162 | 90 | 406 |

### 13.3 Per-Label Fold-10 Performance (Reliability-Guided XGBoost Full, `reports/reliability_guided_full_per_label_metrics.csv`)

| Class | Support (+) | F1 | Precision | Sensitivity | Specificity | AUROC | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `NORM` | 963 | 0.8110 | 0.7586 | 0.8712 | 0.7766 | 0.9034 | 928 | 267 | 124 | 839 |
| `MI` | 550 | 0.6309 | 0.5458 | 0.7473 | 0.7873 | 0.8515 | 1266 | 342 | 139 | 411 |
| `STTC` | 521 | 0.6714 | 0.6248 | 0.7255 | 0.8613 | 0.8847 | 1410 | 227 | 143 | 378 |
| `HYP` | 262 | 0.5799 | 0.5652 | 0.5954 | 0.9367 | 0.8847 | 1776 | 120 | 106 | 156 |
| `CD` | 496 | 0.6609 | 0.7116 | 0.6169 | 0.9254 | 0.8709 | 1538 | 124 | 190 | 306 |

Generated confusion-matrix figures already exist in `reports/`:
- `reports/1d_cnn_confusion_matrices.png`
- `reports/random_forest_confusion_matrices.png`
- `reports/xgboost_confusion_matrices.png`
- `reports/reliability_guided_full_confusion_matrices.png`

### 13.4 Discussion of Dataset Results

- The **1D CNN** outperformed all tabular models on overall Macro F1 (`0.7130`), Micro F1 (`0.7524`), and Macro AUROC (`0.9134`), showing that direct temporal representation across raw 12-lead waveforms captures discriminative patterns beyond summary tabular features.
- On the lowest-support class **`HYP`** (`262` positives), the **tabular models** achieved higher F1 (`0.5799` for full reliability-guided XGBoost, `0.5729` for baseline XGBoost, `0.5670` for RF) and precision (`0.5652` vs `0.3240`) than the 1D CNN (`0.4252`, `338 FP` vs `162 TP`), indicating complementary strengths and class-imbalance sensitivity in the CNN checkpoint. A read-only validation-fold threshold sweep (`reports/cnn_verification/validation_hyp_threshold_sweep.csv`) found `HYP` F1 `0.4981` at threshold `0.68` vs `0.4644` at `0.50` on fold 9 only; this remains a future candidate and was not applied retroactively to the held-out fold-10 evaluation.
- Adding the real `reliability_score` feature to XGBoost produced a small positive delta in Macro F1 (`+0.0024`), Macro AUROC (`+0.0010`), Macro Sensitivity (`+0.0011`), and Macro Specificity (`+0.0017`), with a slight decrease in Micro F1 (`-0.0010`) and exact-match accuracy (`-0.0046`). No claim of statistically significant superiority is made without paired significance testing.

### 13.5 Individual Demonstration Record (Distinct from Test-Set Metrics)

During the Phase 5 read-only dashboard audit, real native PTB-XL record **`records500/00000/00001_hr`** (`5000 × 12`, `500.0 Hz`, `mV`) was uploaded through the Streamlit Dashboard to verify end-to-end execution—**not** as a performance benchmark:

- **Extracted measurements (consistent across Dashboard, Clinical Summary, ECG Analysis, and Reports):** `HR 63.9 bpm`, `RR 938.6 ms`, `PR 95.2 ms`, `QRS 105.1 ms`, `QT 402.9 ms`, `QTc 421.7 ms`, `Axis 10.5°`, `SDNN 17.3 ms`, `RMSSD 22.3 ms`, `pNN50 11.1%`.
- **Reliability output:** `0.6742` (`67%`, `"Moderate"`; `mean_lead_reliability_score = 0.6752`, `feature_component_score = 0.6738`; `189/193` expected features available, `2` suspicious, `2` unavailable).
- **Four-model agreement:** All four active models returned `NORM: True` (abnormal classes `False`): `cnn` `0.981`, `random_forest` `0.778`, `xgboost` `0.919`, `reliability_guided_xgboost_full` `0.890` (uncalibrated scores suppressed in the clinician UI; dashboard displayed qualitative assessment `"No abnormality detected by evaluated models"`).

---

## 14. Image Processing Limitations (Critical Safety Boundary)

**Rasterized ECG images are not equivalent to native acquired digital ECG signals.**

The repository includes an image/PDF inspection pipeline (`ui/ecg_image_loader.py`, `ui/ecg_image_processing.py`, `ui/ecg_printed_report.py`) supporting preview rendering, orientation/crop controls, pink-grid periodicity analysis, calibration-pulse detection, lead-label OCR, printed-report OCR, and conservative waveform tracing. However:

1. Resampling a raster trace onto a 500-points/s display grid cannot establish native 500 Hz acquisition samples, physical millivolt integrity, or exact cross-lead temporal alignment.
2. In `ui/ecg_image_processing.py`, `full_signal` is unconditionally set to `None`, keeping **automated model inference disabled** for image and PDF uploads.
3. Missing or ambiguous lead labels are never inferred from layout position.
4. OCR-extracted printed measurements and machine interpretations (e.g., `HR`, `PR`, `QRS`, `QT`, `QTc`, `Axis`) are always displayed as **unverified printout text requiring human review**.
5. Real ECG photo validation confirmed that both `tests/real_ecg_photos/ecg_details.png` and `ecg_nodetails.png` failed grid periodicity (`0.0856` and `0.2100`, below the `0.45` gate) and lacked visible calibration pulses; all safety gates remained fail-closed.

Image-based automated diagnosis is **not** an implemented capability of this system.

---

## 15. Application Screenshots Checklist

*(No screenshots are fabricated here. Capture these live from `.\.venv\Scripts\python.exe -m streamlit run app.py` for the final academic submission deck/appendix.)*

- [ ] **1. Dashboard** — Upload hero card, accepted formats note, and post-analysis Clinical Review Summary with waveform preview.
- [ ] **2. Clinical Summary** — Measured intervals, qualitative abnormality status, recommended next steps, and research-only disclaimer.
- [ ] **3. ECG Analysis** — Interactive 12-lead waveform plot (raw/filtered selector), measured interval grid, and lead-wise heart rates.
- [ ] **4. Signal Quality** — Overall quality band (`Moderate` / `High` / `Low`), record reliability progress bar, and per-lead reliability bar chart.
- [ ] **5. Reports** — All four download buttons (`PDF`, `CSV`, `JSON`, `PNG`) and session report history card.
- [ ] **6. Native ECG Prediction Results** — Analysis outcome on a valid native 12-lead record (e.g., `00001_hr.npz`), noting qualitative-only clinician presentation.
- [ ] **7. Reliability Assessment** — Per-lead reliability breakdown showing the `0.30` lead / `0.70` feature weighting explanation and non-diagnostic disclaimer.
- [ ] **8. Image Upload Validation Warning** — Uploading `tests/real_ecg_photos/ecg_details.png` showing retained preview, unverified OCR printout section, and disabled model inference notice.
- [ ] **9. Project Architecture** — Rendered diagram from Section 6 (plus optional existing confusion-matrix PNGs from `reports/`).

---

## 16. Limitations

- **Research prototype only:** Not clinically validated; cannot replace physician review or medical devices.
- **Single-dataset evaluation:** Trained and tested solely on PTB-XL without external hospital/vendor validation.
- **Uncalibrated probabilities:** Returned model probabilities are native scores (`probabilities_calibrated: false`), not calibrated event probabilities.
- **Class imbalance / `HYP` sensitivity:** `HYP` shows lower F1 (`0.4252`) and precision (`0.3240`) in the 1D CNN model than higher-support classes.
- **Heuristic quality and reliability scores:** SNR-based lead scores and weighted feature reliability are transparent engineering metrics, not clinical quality standards.
- **Short HRV window:** Exploratory HRV metrics on 10-second strips are not clinically validated.
- **No automated image-based diagnosis:** Rasterized images/PDFs never enter model inference; OCR text is unverified.
- **OCR CPU latency:** `ch_PP-OCRv4` (`rapidocr_onnxruntime`) can require several minutes per large full-page synthetic/photographed image on CPU.
- **Provenance notes from `reports/cnn_verification/cnn_evaluation_report.md`:** Training loss fell from `0.7242` to `0.4653` while validation Macro F1 peaked at epoch 8 (compatible with mild overfitting, though train F1/AUROC were not saved); optimizer state is not stored in the checkpoint (`AdamW` in code vs `Adam` stated elsewhere); and `predict_ecg.py` contains a stale `"12-record smoke-test model"` note relative to the full-dataset checkpoint.
- **Minor non-blocking UI items noted in Phase 5 audit:** Leading space in `.streamlit/config.toml` (`dataframeHeaderTextColor = " #382631"`), generic Reports empty-state message after incomplete image digitization, sidebar `Active record:` label set prior to the `try:` block on failed runs, and minor metric capitalization differences across pages.

---

## 17. Future Scope

- External validation on independent multi-center 12-lead ECG datasets.
- Post-hoc probability calibration (e.g., temperature scaling or Platt/isotonic calibration) fitted strictly on validation folds.
- Reliability-aware fusion directly inside the 1D CNN architecture (beyond the current `use_reliability=false` checkpoint).
- Class-imbalance mitigation and calibration tuning targeted at underrepresented classes such as `HYP`.
- Faster OCR pipelines and physically calibrated digitization validation before considering image-derived model inputs.
- Automated optimization and full-coverage regression execution for the slow end-to-end OCR tests (`3` timed out at the 5-minute cap; `5` remain unrun in `.venv`).

---

## 18. Conclusion

This project delivers a verified, transparent, and fail-closed research prototype for quality-aware 12-lead ECG analysis. On the patient-isolated PTB-XL Fold-10 test set (`n = 2,158`), the 1D CNN achieved the strongest overall ranking and F1 performance (`Macro F1 = 0.7130`, `Macro AUROC = 0.9134`), while reliability-guided XGBoost achieved `Macro F1 = 0.6708` and `Macro AUROC = 0.8790` (with stronger `HYP` precision/F1 than the CNN). Across automated testing (`186` passed, `0` assertion failures) and a five-page read-only dashboard audit, the native digital workflow, reliability framing, report exports, and raster-image safety gates operated as designed, making the application ready for academic demonstration.

---

## 19. References and Verified Project Sources

*(Only project-internal files and software packages verified directly in this workspace are cited. Add formal academic paper citations—e.g., the PTB-XL dataset publication—if required by your institution's formatting guidelines.)*

1. Project dataset directory and metadata: `data/ptb-xl/ptbxl_database.csv`, `data/ptb-xl/LICENSE.txt` (CC BY 4.0), `data/ptb-xl/ptbxl_v103_changelog.txt`.
2. Model comparison reports: `reports/ml_model_comparison_report.md`, `reports/reliability_guided_full_model_comparison.md`.
3. Per-model evaluation JSON/CSV artifacts and CNN audit: `reports/cnn_training_report.json`, `reports/1d_cnn_per_label_metrics.csv`, `reports/cnn_verification/cnn_evaluation_report.md`, `reports/cnn_verification/excluded_records.csv`, `reports/cnn_verification/validation_hyp_threshold_sweep.csv`, `reports/random_forest_report.json`, `reports/random_forest_baseline_report.json`, `reports/xgboost_report.json`, `reports/reliability_guided_report.json`, `reports/reliability_guided_full_report.json`, `reports/reliability_guided_full_per_label_metrics.csv`.
4. Full reliability generation log: `reports/reliability_pipeline_progress.md`.
5. Deployment handover and model configuration: `deployment/HANDOVER.md`, `deployment/model_config.json`.
6. Key software packages (`requirements.txt`): PyTorch `2.15.0`, XGBoost `3.2.0`, scikit-learn `1.9.1`, NeuroKit2 `0.3.0`, SciPy `1.17.1`, WFDB `6.1.0`, Streamlit `1.67.0`, OpenCV `4.14.0`, `rapidocr-onnxruntime 1.4.4`, ReportLab `4.5.1`.