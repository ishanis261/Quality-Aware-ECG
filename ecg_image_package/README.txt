# 12-lead ECG image research prototype

## Contents
- `ECG_Image_to_Signal_Research_Report.docx` and `.pdf`: technical report and operating instructions
- `ecg_image_pipeline.py`: image/PDF to per-lead waveform CSVs, overlay QC, feature and quality tables
- `ecg_train_classifier.py`: patient-level reliability-weighted Random Forest baseline
- `requirements.txt`: Python dependencies

## Setup
Use Python 3.10 or 3.11 in a fresh environment:
```bash
python -m venv ecg-env
# Windows:
ecg-env\Scripts\activate
# macOS/Linux:
source ecg-env/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the supplied 1536x1024 image
Copy the image into this folder, then:
```bash
python ecg_image_pipeline.py --input "Abnormal 12-Lead ECG Printout.webp" --out ecg_output
```

## Run a PDF
```bash
python ecg_image_pipeline.py --input "your_ecg.pdf" --page 0 --dpi 300 --out ecg_output
```
The supplied ROI coordinates are for the displayed WEBP image. A PDF rendered at 300 dpi will have different dimensions and will NOT automatically match those ROIs. For a different size/layout, first resize/crop consistently or edit `LEAD_ROIS` in the script. Confirm the grid scale and set `--pixels-per-mm` correctly.

## Outputs
- `<lead>_signal.csv`: `time_s`, `voltage_mV`
- `<lead>_overlay.png`: extracted trace drawn over the lead crop; visually inspect
- `<lead>_mask.png`: dark-ink mask used for extraction
- `lead_features.csv`: estimated intervals/amplitudes by lead
- `lead_quality.csv`: heuristic quality metrics by lead
- `ecg_features.json`: run metadata and all outputs

## Training
Prepare one row per patient in `patient_features.csv`, with `patient_id`, `label`, numeric feature columns and optionally `reliability_score` in [0,1]. Use adjudicated reference labels, not the ECG machine's interpretation.
```bash
python ecg_train_classifier.py --csv patient_features.csv --label label --patient-id patient_id --quality-column reliability_score --out model_output
```
The script makes a patient-level split and reports balanced accuracy, macro-F1, class-wise precision/recall and confusion matrix. For multiple rows per patient or repeated recordings, use a grouped validation design and keep all rows from one patient in a single fold.

## Safety and scientific limitations
This is a research prototype, not a medical device. It does not produce a diagnosis. Verify each overlay, calibrate pixels/mm, and validate waveform and interval errors against original digital ECG or expert-adjudicated reference measurements. Short 3x4 lead strips may not contain enough beats for reliable QT/PR estimation. The 500 Hz output is interpolation from image pixels and is not equivalent to a true 500 Hz acquisition. The SNR is only a proxy; the image does not contain a clean reference signal. Do not use model output for patient care.
