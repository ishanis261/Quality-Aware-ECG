# ECG ML Model Handover

## Scope

This package exposes the four existing trained models for Streamlit integration.
It does not retrain models, extract tabular features, calculate reliability scores,
or calibrate probabilities.

Use:

```python
from deployment.predict import ECGModelBundle

bundle = ECGModelBundle(project_root)
tabular_predictions = bundle.predict_tabular(
    feature_row,
    reliability_score=real_record_reliability_score,
)
cnn_prediction = bundle.predict_cnn(raw_signal, fs=500.0)
all_predictions = bundle.predict_all(
    feature_row,
    raw_signal,
    fs=500.0,
    reliability_score=real_record_reliability_score,
)
```

Each model result contains:

- `class_names`: `NORM`, `MI`, `STTC`, `HYP`, `CD`
- `probabilities`: one positive-class score per diagnostic class
- `predictions`: thresholded Boolean decisions
- `thresholds`: the exact threshold used per class
- `probabilities_calibrated: false`

The scores are native model probabilities/sigmoid outputs. No probability
calibration was performed, so the dashboard must not label them as calibrated
confidence values.

## Saved artifacts

| Model | Artifact | Input |
|---|---|---|
| Baseline XGBoost | `saved_models/xgboost_model.joblib` | 183 numerical ECG features |
| Reliability-guided XGBoost | `saved_models/reliability_guided_xgboost.joblib` | 183 numerical ECG features plus real `reliability_score` |
| Full reliability-guided XGBoost | `saved_models/reliability_guided_xgboost_full.joblib` | 183 numerical ECG features plus real `reliability_score` |
| 1D CNN | `saved_models/cnn_model.pt` | raw 12-lead waveform, 5000 samples at 500 Hz |

The tabular joblib artifacts contain the authoritative `feature_names` list.
The handover utility reads those lists at load time, validates that both
reliability models use the baseline feature order with `reliability_score`
appended last. Do not alphabetically sort or otherwise reorder the feature
columns. An older local Random Forest artifact is not part of this four-model
bundle.

## Tabular input contract

`feature_row` must contain every one of the 183 trained numerical columns. Extra
metadata columns are ignored. The feature extraction pipeline that creates this
row is the existing full pipeline writing
`data/processed/ml_features/ptbxl_full_features.csv`; this deployment package
does not reproduce that extraction.

For the reliability-guided model, pass the real record-level score from
`data/processed/ml_reliability_full/record_reliability.csv` or from the live
reliability pipeline. It must be finite and in `[0, 1]`. Missing scores raise an
error; no score is fabricated.

The reliability CSV contains labels and metadata for auditability, but the model
input uses only `reliability_score` from that table. Diagnostic labels are never
used as input features.

## CNN input contract

Pass raw physical ECG values in mV with shape `(5000, 12)` and `fs=500.0`.
The utility applies the exact training preprocessing:

1. Fourth-order Butterworth bandpass, 0.5–40 Hz.
2. Zero-phase `scipy.signal.sosfiltfilt` filtering across time.
3. Transpose to `(12, 5000)`.
4. Per-lead normalization: `(x - lead_mean) / (lead_std + 1e-6)`.
5. Add a batch dimension and run the CNN.

The checkpoint has `use_reliability=false`; do not pass a reliability tensor to
the CNN.

## Thresholds

Baseline XGBoost and full reliability XGBoost thresholds are loaded from their
saved reports at runtime:

- XGBoost: NORM 0.40, MI 0.50, STTC 0.62, HYP 0.52, CD 0.58
- Full reliability XGBoost: NORM 0.46, MI 0.38, STTC 0.46, HYP 0.46, CD 0.52

The CNN report/checkpoint does not serialize a threshold. Training and evaluation
used the `train_cnn.py` default threshold of 0.5, so the package records five
0.5 thresholds with that provenance explicitly.

## Validation

Run the read-only held-out smoke test:

```powershell
& .\venv\Scripts\python.exe deployment\validate_handover.py `
  --raw-dataset-dir D:\miniproject\ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3
```

This selects one official fold-10 record, loads all four artifacts, and checks
that each returns five-class probabilities and predictions. It does not write
or modify models, reports, datasets, or feature outputs.
