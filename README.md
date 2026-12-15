# Quality-Aware 12-Lead ECG Analysis

Research prototype for ECG feature extraction, signal-quality assessment, and reliability-guided cardiac abnormality detection.

## Run the dashboard

From the project root, install the declared dependencies and start Streamlit:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The clinician-facing dashboard provides ECG upload and visualization, extracted
measurements, signal reliability, model results, and report exports. Reports are
available as PDF, CSV, JSON, and PNG.

The trained inference pipeline accepts 10-second, 500 Hz, standard 12-lead ECGs
in physical millivolts. Upload an NPZ containing `raw_signal` (5000 × 12),
`fs` (500), `lead_names` (standard lead names), and `units` (mV for every lead),
or a CSV with one labeled column per lead and 5000 rows.

PNG/JPG/JPEG images and single- or multi-page PDFs can also be uploaded for
preview, page selection, orientation correction, OCR/embedded-text inspection,
grid/calibration-pulse detection, and conservative waveform digitization. Model
inference on an image or PDF upload is enabled only when all 12 standard leads,
25 mm/s paper speed, 10 mm/mV gain, 10-second strip durations, physical mV
units, and high-confidence finite 5000-sample waveforms at 500 Hz are
explicitly verified; otherwise inference is rejected. No paper speed, gain,
sampling rate, duration, lead ordering, or mV units are silently assumed.

For the supplied reference ECG only, the Dashboard may display image-derived
waveforms from `ecg_output/` when the uploaded file matches that sample.
Printed measurements are identified as OCR-extracted and unverified. Image
model inference remains disabled unless the upload passes the same complete
digital waveform validation requirements. Fixed-ROI artifacts are never
applied to other uploads.

The installed model contracts require all twelve leads, exactly 5000 samples,
and 500 Hz. Inputs that do not meet those requirements are rejected rather than
resampled, padded, or silently replaced.

PTB-XL WFDB physical signals, original lead names, and units are preserved by
the loader. The existing analysis contract requires millivolts; non-mV WFDB
units are reported and rejected rather than silently converted or normalized.

## Models and interpretation

The report model families are 1D CNN, Random Forest, baseline XGBoost, and full
reliability-guided XGBoost. The available baseline XGBoost, full
reliability-guided XGBoost, and CNN artifacts are loaded and run on validated
ECGs. The configured Random Forest artifact
(`saved_models/random_forest.joblib`) is missing, so Random Forest is shown as
unavailable; it is not substituted with another model. The full-guided model
uses the measured record reliability score and stored feature order. Model
probabilities are uncalibrated.

Model outputs show each available model's actual probability, saved threshold,
and threshold-based classification for NORM, MI, STTC, HYP, and CD. They are
research outputs, not diagnoses.

Signal quality scores are heuristic engineering estimates based on SNR, and
the overall reliability score aggregates lead and feature reliability using
the weights defined in `src/reliability.py`. Neither is a clinical measure.
PR, QRS, QT, and QTc measurements are shown only when the existing delineation
pipeline reports valid measurements; unavailable intervals are not estimated.
Model evaluation reports remain in `reports/` for the project's research
documentation.

## Limitations

- This is a research-only prototype and must not be used for clinical decisions.
- Severe symptoms such as chest pain, severe breathlessness, or fainting require
  immediate emergency medical attention regardless of model output.
- Model evaluation was performed on the PTB-XL dataset; external validation is
  not included.
- Feature extraction requires NeuroKit2 and may report unavailable intervals
  when waveform delineation cannot validate them.
- No complete PTB-XL dataset is bundled or downloaded automatically.