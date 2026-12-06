# Quality-Aware 12-Lead ECG Analysis

Research prototype for ECG feature extraction, signal-quality assessment, and reliability-guided cardiac abnormality detection.

## Run the dashboard

From the project root, install the declared dependencies and start Streamlit:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The trained inference pipeline accepts 10-second, 500 Hz, standard 12-lead ECGs
in physical millivolts. Upload an NPZ containing `raw_signal` (5000 × 12),
`fs` (500), `lead_names` (standard lead names), and `units` (mV for every lead),
or a CSV with one labeled column per lead and 5000 rows. The dashboard also
offers locally available preprocessed NPZ records. It does not download the
PTB-XL dataset.

The installed model contracts require all twelve leads, exactly 5000 samples,
and 500 Hz. Inputs that do not meet those requirements are rejected rather than
resampled, padded, or silently replaced.

## Models and interpretation

The dashboard loads the baseline XGBoost, both saved reliability-guided
XGBoost artifacts, and the 1D CNN. A missing Random Forest artifact is reported
as unavailable; it does not prevent other models from loading. The reliability
models use the actual signal-derived reliability score and feature order
recorded by the trained artifacts. CNN and XGBoost probability outputs are
uncalibrated.

Model labels are research outputs, not diagnoses. The dashboard's Low,
Moderate, and High triage bands count threshold-positive non-NORM classes from
the full reliability-guided model: Low means none are positive and reliability
is at least 0.50; Moderate means one is positive or reliability is below 0.50;
High means at least two are positive and reliability is at least 0.50. These
heuristic categories are not clinically validated.

Signal quality scores are heuristic engineering estimates based on SNR, and
the overall reliability score aggregates lead and feature reliability using
the weights defined in `src/reliability.py`. Neither is a clinical measure.
PR, QRS, QT, and QTc measurements are shown only when the existing delineation
pipeline reports valid measurements; unavailable intervals are not estimated.
Evaluation metrics shown in the dashboard come from saved held-out test reports.

## Limitations

- This is a research-only prototype and must not be used for clinical decisions.
- Model evaluation was performed on the PTB-XL dataset; external validation is
  not included.
- Feature extraction requires NeuroKit2 and may report unavailable intervals
  when waveform delineation cannot validate them.
- No complete PTB-XL dataset is bundled or downloaded automatically.