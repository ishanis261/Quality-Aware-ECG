# Quality-Aware 12-Lead ECG Analysis

Research prototype for ECG feature extraction, signal-quality assessment, and reliability-guided cardiac abnormality detection.

## Run the dashboard

From the project root, install the declared dependencies and start Streamlit:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The dashboard provides an overview, ECG analysis and viewer, feature and signal
quality pages, model results, saved model evaluation, and report exports.
Reports can be downloaded as a branded multi-page PDF, a high-resolution PNG
summary, strict JSON research data, or individual CSV tables.
The Risk Assessment & Clinical Guidance page adds non-validated research
workflow flags from the four saved model outputs and measured reliability; it
does not provide diagnosis, clinical triage, or patient-risk percentages.

The trained inference pipeline accepts 10-second, 500 Hz, standard 12-lead ECGs
in physical millivolts. Upload an NPZ containing `raw_signal` (5000 × 12),
`fs` (500), `lead_names` (standard lead names), and `units` (mV for every lead),
or a CSV with one labeled column per lead and 5000 rows. The dashboard also
offers locally available preprocessed NPZ records. When the complete PTB-XL
dataset is present under `data/ptb-xl/`, the dashboard can search its metadata
and load one selected `records500/` ECG on request; it reads no waveform files
when the app starts. The dataset is not downloaded by the app and is excluded
from Git.

PNG/JPG/JPEG images and single- or multi-page PDFs can also be uploaded for
preview, page selection, orientation correction, OCR/embedded-text inspection,
grid/calibration-pulse detection, and conservative waveform digitization. Model
inference on an image or PDF upload is enabled only when all 12 standard leads,
25 mm/s paper speed, 10 mm/mV gain, 10-second strip durations, physical mV
units, and high-confidence finite 5000-sample waveforms at 500 Hz are
explicitly verified; otherwise inference is rejected with the specific reason
and any partial lead traces are shown for preview only. No paper speed, gain,
sampling rate, duration, lead ordering, or mV units are silently assumed.

For the supplied reference ECG only, the Dashboard displays a seven-section
image-extraction report from the regenerated `ecg_output/` artifacts when the
uploaded file matches that sample. Printed measurements and interpretation are
shown as unconfirmed OCR text with source/confidence details, separately from
low-reliability waveform-derived HR/RR estimates. PR, QRS, QT, QTc, and ST
remain unavailable when the short strips cannot support them, and model
inference remains disabled. The fixed-ROI artifacts are never applied to
other uploads.

The installed model contracts require all twelve leads, exactly 5000 samples,
and 500 Hz. Inputs that do not meet those requirements are rejected rather than
resampled, padded, or silently replaced.

PTB-XL WFDB physical signals, original lead names, and units are preserved by
the loader. The existing analysis contract requires millivolts; non-mV WFDB
units are reported and rejected rather than silently converted or normalized.

## Models and interpretation

The dashboard loads the baseline XGBoost, both saved reliability-guided
XGBoost artifacts, and the 1D CNN. These are the four active model integrations;
an older ignored Random Forest artifact in a local workspace is not loaded. The
reliability models use the actual signal-derived reliability score and feature
order recorded by the trained artifacts. CNN and XGBoost probability outputs
are uncalibrated.

Model labels are research outputs, not diagnoses. The research follow-up flags
use the actual per-class threshold decisions from all four saved models. A
result is inconclusive if any expected model output is missing or invalid, or
if overall or lead reliability falls below the existing 0.50 engineering
caution boundary. Low requires complete agreeing outputs and no evaluated
abnormal superclass flagged. Moderate covers possible abnormal outputs or
model disagreement. High requires all four models to agree on at least one
abnormal superclass, no class-level disagreement, and sufficient signal
reliability. These are non-validated workflow rules, not clinical thresholds or
patient-risk estimates.

Clinical guidance is mapped only to the PTB-XL diagnostic superclasses
supported by the models: NORM, MI, STTC, HYP, and CD. The outputs do not provide
specific SCP-code subtypes or confirm a medical condition. Suggested
assessments are general examples for healthcare professionals to consider,
not patient-specific advice or treatment recommendations.

Signal quality scores are heuristic engineering estimates based on SNR, and
the overall reliability score aggregates lead and feature reliability using
the weights defined in `src/reliability.py`. Neither is a clinical measure.
PR, QRS, QT, and QTc measurements are shown only when the existing delineation
pipeline reports valid measurements; unavailable intervals are not estimated.
Evaluation metrics shown in the dashboard come from saved held-out test reports.

## Limitations

- This is a research-only prototype and must not be used for clinical decisions.
- Severe symptoms such as chest pain, severe breathlessness, or fainting require
  immediate emergency medical attention regardless of model output.
- Model evaluation was performed on the PTB-XL dataset; external validation is
  not included.
- Feature extraction requires NeuroKit2 and may report unavailable intervals
  when waveform delineation cannot validate them.
- No complete PTB-XL dataset is bundled or downloaded automatically.
