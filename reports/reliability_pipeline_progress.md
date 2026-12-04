# Reliability Pipeline Progress

Last verified: 2026-12-04

## Completed and protected

- Full numerical feature extraction is complete in `data/processed/ml_features/ptbxl_full_features.csv`.
  - 21,388 unique ECG records.
  - `data/processed/ml_features/ptbxl_full_feature_status.csv` reports 21,388 processed records and no failures.
- Real reliability extraction is complete for the available reliability-covered subset in
  `data/processed/ml_reliability_full/`.
  - 3,750 unique ECG records.
  - Record, lead, feature, and status outputs have matching 3,750-record coverage.
  - Reliability scores are real values in the range 0.3391–0.9070.
- Existing baseline RF/XGBoost/CNN outputs were preserved and not retrained.

## Newly completed resume step

- Reliability-guided XGBoost was trained using only the 3,750 feature rows covered by
  `record_reliability.csv`; missing reliability values were not fabricated.
- Fold sizes for this subset are train=2,811; validation=456; test=483.
- Outputs:
  - `saved_models/reliability_guided_xgboost.joblib`
  - `reports/reliability_guided_report.json`
  - `reports/reliability_guided_per_label_metrics.csv`
  - `reports/reliability_guided_confusion_matrices.png`

## Previous continuation boundary

Before the external PTB-XL path was supplied, only 3,750 records had reliability scores. The
full-generation step was intentionally deferred at that point. The external dataset is now
available and the remaining records have been processed below.

## Full reliability generation completed

- External dataset: `D:/miniproject/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3`
- Existing 3,750 records were skipped using `--resume`.
- Newly processed records: 17,638.
- Total committed reliability records: 21,388.
- Failed records: 0.
- Status counts: 20,388 `processed`, 1,000 `already_processed_before_resume`.
- No feature extraction was repeated.
- Record, lead, feature, and status outputs have consistent ECG-ID coverage.
- No duplicate ECG IDs were found.
- Patient IDs, diagnostic labels, and stratification folds match the eligible PTB-XL metadata.
- Reliability scores are finite and within `[0, 1]`:
  - Record score range: `0.3087401603`–`0.9730861070`.
  - Feature/lead score range: `0.0`–`1.0`.
- Independent verification passed all checks.
- Pre-generation SHA-256 checksums are preserved in
  `reports/reliability_outputs_pre_generation_sha256.json`.

## Full reliability-guided training completed

- Full join verified: 21,388 feature rows matched 21,388 reliability rows by `ecg_id`.
- Model inputs: 183 numerical ECG features plus the real `reliability_score` feature.
- Target labels and reliability-output metadata columns were excluded from model inputs.
- Patient-wise split preserved: train=17,084 (folds 1-8), validation=2,146 (fold 9),
  test=2,158 (fold 10); patient overlap across splits was zero.
- Hyperparameter candidates and per-label thresholds were selected using training and
  validation data only. Fold 10 was evaluated once after refitting on train+validation.
- Selected XGBoost parameters: 400 estimators, depth 6, learning rate 0.05,
  subsample 0.85, column subsampling 0.85.
- Selected thresholds: NORM=0.46, MI=0.38, STTC=0.46, HYP=0.46, CD=0.52.
- Fold-10 metrics:
  - Macro F1: `0.6708`
  - Micro F1: `0.7011`
  - Macro AUROC: `0.8790`
  - Macro sensitivity: `0.7113`
  - Macro specificity: `0.8575`
- New artifacts (separate filenames):
  - `saved_models/reliability_guided_xgboost_full.joblib`
  - `reports/reliability_guided_full_report.json`
  - `reports/reliability_guided_full_model_comparison.json`
  - `reports/reliability_guided_full_model_comparison.md`
  - `reports/reliability_guided_full_per_label_metrics.csv`
  - `reports/reliability_guided_full_confusion_matrices.png`

## Streamlit handover package completed

- Added `deployment/predict.py` with artifact-backed loading and feature-order validation.
- Added `deployment/model_config.json` and `deployment/HANDOVER.md`.
- Added read-only validation runner `deployment/validate_handover.py`.
- Tabular models require the exact 183 trained feature columns in artifact order.
- The full reliability model appends a real finite `reliability_score` as feature 184;
  missing reliability scores raise an error rather than being fabricated.
- CNN contract is raw `(5000, 12)` ECG at 500 Hz, 0.5-40 Hz fourth-order zero-phase
  filtering, transpose to `(12, 5000)`, and per-lead z-normalization with `1e-6` epsilon.
- RF, XGBoost, and full reliability XGBoost thresholds are loaded from their saved reports.
  CNN uses the training script's documented default threshold 0.5; this was not serialized
  in the checkpoint and is explicitly labeled as such.
- No probability calibration was performed; all returned probabilities are marked
  `probabilities_calibrated: false`.
- Held-out validation passed on fold-10 record `00009_hr` (ECG ID 9): all four models
  loaded and returned one five-class prediction/probability row.
