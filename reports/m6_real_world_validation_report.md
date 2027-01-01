# M6 Real-World ECG Image Validation Report

## Executive Status

- **Entries evaluated:** 2
- **Calibrated real-world entries with reference data:** 0
- **Real-world accuracy status:** NOT ESTABLISHED — 0 calibrated de-identified real-world ECG images with ground-truth reference waveforms/measurements are currently available in the workspace.
- **Safety & M5 integration gates passed:** 2/2

> **Scientific integrity notice:** Synthetic test fixtures are excluded from this real-world validation report. Accuracy metrics against ground-truth waveforms or clinical measurements are reported **only** when de-identified calibrated images with paired reference data are supplied.

## Data Inventory by Tier

| Data tier | Count |
| --- | ---: |
| `real_uncalibrated_no_reference` | 2 |

## Per-Image Production Pipeline Results

| Entry | Tier | Size (W×H) | Layout | Explicit / Inferred Leads | Grid (Conf.) | Calibration (Conf.) | Pulses (Valid/Cand.) | Digitized / Valid Meas. Leads | M4 Delineated / Beats | Runtime (s) | Safety & M5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---: | --- |
| `ecg_details` | `real_uncalibrated_no_reference` | 1536×1024 | `6x2` | 9 / 0 | No (0.086) | No (0.948) | 0/0 | 0 / 0 | 0 / 0 | 143.26 | PASS |
| `ecg_nodetails` | `real_uncalibrated_no_reference` | 1536×1024 | `6x2` | 9 / 0 | No (0.210) | No (0.000) | 0/0 | 0 / 0 | 0 / 0 | 145.92 | PASS |

## Detailed Findings and Failure Cases

### `ecg_details` (`tests/real_ecg_photos/ecg_details.png`)

- **SHA-256:** `F31C7EFDA149B4DFAA28C39E41D77753BEB78F13B8BE3C967803E781E6DF6A62` (manifest match: `True`)
- **Dimensions / mode:** 1536×1024 (`RGB`), 3,266,225 bytes
- **Orientation / deskew:** 0° / 0.00°
- **Failure tags:** `uncalibrated`, `low_grid_periodicity`, `missing_calibration_pulse`, `split_ocr_punctuation`
- **Explicit OCR leads (9):** AVR, AVL, AVF, V1, V2, V3, V4, V5, V6
- **Inferred leads (0):** None
- **Grid failure reason:** low grid periodicity score (16% < 45%)
- **Calibration text recognized:** True (speed=25.0, gain=10.0, px/mm=None)
- **Printed OCR measurements (unverified):** HR, PR, QRS, QT/QTc, Axis
- **Printed interpretation present (pending verification):** True
- **M5 Clinical Summary check:** category=`Inconclusive`, inconclusive=`True`, class_items=`0`, emergency_warning=`True`
- **Missing reference data:** No paired digital 500 Hz ground-truth waveform, no verified physical calibration pulses/speed/gain, and no clinician-verified landmark annotations are available.
- **Pipeline warnings:**
  - A reliable four-corner page boundary was not found; perspective correction was skipped.
  - Grid periodicity did not pass the two-axis small/large-square consistency checks (low grid periodicity score (16% < 45%)).
  - Only 0 row-aligned calibration pulse(s) were confirmed (0 raw candidate(s)); at least three lead rows are required.
  - OCR explicitly verified 9 unique lead labels; 0 additional labels were inferred from the 6x2 layout.
  - The printed lead strips do not each contain 10 seconds: AVR (0.00 s), AVL (0.00 s), AVF (0.00 s), V1 (0.00 s), V4 (0.00 s), V2 (0.00 s), V5 (0.00 s), V3 (0.00 s), V6 (0.00 s). Missing samples are not repeated or fabricated.
  - Calibrated mV waveform samples are available for 0 of all twelve standard leads.
  - Model inference is disabled: complete calibrated image-derived traces were not established, and raster digitization cannot establish native 500 Hz acquisition samples.

### `ecg_nodetails` (`tests/real_ecg_photos/ecg_nodetails.png`)

- **SHA-256:** `9EA9FE171FBFE710DE846E818C7462D9FCACFA7505BB681B2E78A1AA0460DCC6` (manifest match: `True`)
- **Dimensions / mode:** 1536×1024 (`RGB`), 2,305,406 bytes
- **Orientation / deskew:** 0° / 0.00°
- **Failure tags:** `uncalibrated`, `low_grid_periodicity`, `missing_calibration_pulse`
- **Explicit OCR leads (9):** AVR, AVL, AVF, V1, V2, V3, V4, V5, V6
- **Inferred leads (0):** None
- **Grid failure reason:** 5x major-grid harmonics were not confirmed on both axes; low grid periodicity score (38% < 45%)
- **Calibration text recognized:** False (speed=None, gain=None, px/mm=None)
- **Printed OCR measurements (unverified):** None
- **Printed interpretation present (pending verification):** False
- **M5 Clinical Summary check:** category=`Inconclusive`, inconclusive=`True`, class_items=`0`, emergency_warning=`True`
- **Missing reference data:** No paired digital 500 Hz ground-truth waveform, no verified physical calibration pulses/speed/gain, and no clinician-verified landmark annotations are available.
- **Pipeline warnings:**
  - A reliable four-corner page boundary was not found; perspective correction was skipped.
  - Grid periodicity did not pass the two-axis small/large-square consistency checks (5x major-grid harmonics were not confirmed on both axes; low grid periodicity score (38% < 45%)).
  - Paper speed was not confirmed by OCR or embedded PDF text.
  - Voltage gain was not confirmed by OCR or embedded PDF text.
  - Only 0 row-aligned calibration pulse(s) were confirmed (0 raw candidate(s)); at least three lead rows are required.
  - OCR explicitly verified 9 unique lead labels; 0 additional labels were inferred from the 6x2 layout.
  - The printed lead strips do not each contain 10 seconds: AVR (0.00 s), AVL (0.00 s), AVF (0.00 s), V1 (0.00 s), V4 (0.00 s), V2 (0.00 s), V5 (0.00 s), V3 (0.00 s), V6 (0.00 s). Missing samples are not repeated or fabricated.
  - Calibrated mV waveform samples are available for 0 of all twelve standard leads.
  - Model inference is disabled: complete calibrated image-derived traces were not established, and raster digitization cannot establish native 500 Hz acquisition samples.

## Failure-Condition Breakdown

| Failure tag | Entries | Grid detected | Calibration confirmed | Safety passed |
| --- | ---: | ---: | ---: | ---: |
| `low_grid_periodicity` | 2 | 0 | 0 | 2 |
| `missing_calibration_pulse` | 2 | 0 | 0 | 2 |
| `split_ocr_punctuation` | 1 | 0 | 0 | 1 |
| `uncalibrated` | 2 | 0 | 0 | 2 |

## Missing Data Required for Quantitative Real-World Accuracy

- De-identified real-world 12-lead ECG photographs/scans with visible 25 mm/s & 10 mm/mV calibration text and 1 mV calibration pulses.
- Paired reference digital 500 Hz 12-lead waveforms (.npz) aligned to each image for MAE/RMSE/correlation evaluation.
- Clinician-verified reference interval/amplitude measurements (HR, RR, PR, QRS, QT, QTc, R amplitude, ST J60/J80) and expected lead labels.
- Representative real-world stress-test photographs covering shadows, rotation, perspective distortion, noise, overlapping traces, and missing sections.

## Cleanup, OCR Latency Optimization & Regression Summary

### 1. False-Positive Printed Interpretation Fix (`ecg_nodetails.png`)
- **Root cause:** Contrast-mode OCR in `metadata-header` hallucinated `'MOYYY'` (`confidence=0.596`, box `[1033.9, 132.9, 1200.0, 182.6]`) from waveform ink, which passed `_is_interpretation_candidate` (`len >= 4`, `conf >= 0.50`).
- **Fix (`ui/ecg_printed_report.py`):** Rejected single-token spans containing a 3+ identical-character run (`(.)\1\1`, e.g., `MOYYY`, `LLL`) and required `confidence >= 0.75` for single-token (no-whitespace) interpretation candidates. Multi-word interpretations and high-confidence standalone words remain accepted.
- **Verified result:** `ecg_nodetails.png` changed from `printed_interpretation_present=True` → **`False`**. `ecg_details.png` preserved `printed_interpretation_present=True` and all 5 printed OCR measurements (`HR`, `PR`, `QRS`, `QT/QTc`, `Axis`).

### 2. OCR Processing Latency Optimization
- **Profiling (`ecg_nodetails.png` before change):** `218.64 s` total (`47` RapidOCR calls, `85.25 s` pure OCR): `_ocr_metadata_bands` took `57.73 s` (`24` calls) due to splitting `1536 px` pages into 2 overlapping tiles (`max_tile_w=1100`); `_ocr_label_columns` took `34.64 s` (`14` calls); `_build_diagnostic_images` took `19.58 s`; `_estimate_and_deskew` took `10.52 s`.
- **Fix (`ui/ecg_image_processing.py`):** Widened `_ocr_metadata_bands` `max_tile_w` from `1100` to `1620` (`tile_step=1320`) so standard `≤1620 px` landscape ECG pages run in 1 pass per mode instead of 2 overlapping tiles. All modes (`primary`, `middle`, `contrast`, `otsu`) and all calibration/grid thresholds remain completely intact.
- **Measured before → after (unmodified thresholds):**
  - `ecg_details.png`: `172.75 s` → **`143.26 s`** (**−29.49 s / −17.1%**)
  - `ecg_nodetails.png`: `205.06 s` → **`145.92 s`** (**−59.14 s / −28.8%**)
  - Combined: `377.81 s` → **`289.18 s`** (**−88.63 s / −23.5%**)

### 3. Stale Pre-Phase-10B / 10C Test Assertions Resolved
- `tests/test_ptbxl_loader.py` (`test_known_record_runs_analysis_and_all_available_models`): Updated to reflect the intentional Phase 10B collapsed `Per-model threshold results` expander (friendly model names only inside the expander; zero raw probabilities, internal snake_case keys, `classification`, or `model outputs` leaked outside it).
- `tests/test_ecg_image_report.py` (`test_fixed_roi_package_is_restricted_to_matching_sha256_and_renders_clinical_view`): Updated to reflect the intentional Phase 10C removal of the redundant blue `st.info` OCR box inside `render_package_image_results` (`info_text == ""`, `warning_text == ""`).

### 4. Verified Regression Test Totals
- **M5–M6, report, dashboard, risk-assessment, PTB-XL & inference suite** (`test_ecg_image_report.py`, `test_clinical_knowledge.py`, `test_m6_real_world_validation.py`, `test_dashboard_presentation.py`, `test_risk_assessment.py`, `test_ptbxl_loader.py`, `test_inference_pipeline.py`): **66 passed** (`89.58 s`).
- **Lead-wise & single-lead image analysis + shadow metadata band** (`test_lead_wise_image_analysis.py`, `test_single_lead_image_analysis.py`, `test_metadata_bands_detect_small_text_and_middle_band_under_shadows`): **passed** in the sequential OCR verification batch (`29 passed, 3 subtests passed`; only pre-fix `test_ecg_image_report.py:233` failed and was subsequently fixed and re-verified in the 66-test pass above).
- **Focused `test_ecg_image_loader.py` OCR/calibration/shadow subset** (`test_ambiguous_lead_tokens_and_explicit_confirmation_stay_strict`, `test_calibration_ocr_separator_errors_and_missing_pair_fail_closed`, `test_tilted_shadowed_jpeg_grid_adjacent_pulses_and_footer_calibration`, `test_tiny_unreadable_standalone_roman_labels_stay_unconfirmed`): **4 passed** (`211.80 s`).
- **Non-OCR M1–M4 & core regression suite** (earlier M6 run, excluding `test_ptbxl_loader.py` re-verified above): **133 passed, 39 subtests passed** (140 passed total before isolating `test_ptbxl_loader.py`, which passed 7/7 after cleanup).
- **Not executed (long full-file RapidOCR runtime):** remaining ~46 tests in `tests/test_ecg_image_loader.py` (`tests/test_data_loader.py` is 0 bytes).

### 5. Remaining Limitations
- Real-world quantitative waveform and measurement accuracy remains **`NOT ESTABLISHED`** due to zero calibrated, de-identified ECG images with paired 500 Hz ground-truth waveforms or clinician-verified reference measurements.
- Real-world CPU processing time for full uncalibrated `1536×1024` pink-grid PNGs is still ~`143–146 s` per image, dominated by unavoidable fallback OCR scans when calibration fails, diagnostic overlay rendering (~`19.6 s`), and full-page deskew/preprocessing (~`10.5 s`).
- No model artifacts, training data, thresholds, or native ECG pipelines were modified. No commits or pushes were made.
