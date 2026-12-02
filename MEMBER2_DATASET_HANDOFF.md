# Member 2 Dataset Handoff

## Dataset status

- Project root: `E:\quality aware ecg\Quality-Aware-ECG`
- All 12 processed ECG signals are present.
- Each NPZ contains a `signal` array with shape `(5000, 12)`, sampled at 500 Hz (10 seconds, 12 leads).
- The NPZ also retains `raw_signal`, `fs`, `lead_names`, and preprocessing metadata.
- The original PTB-XL raw dataset was not modified.

## Per-record signals and labels

Each processed signal is located at:
`data\processed\multi_record\<record_id>\<record_id>_preprocessed.npz`

| Record ID | Processed signal file | Shape | Sampling rate | Leads | Diagnostic label(s) |
|---|---|---:|---:|---:|---|
| `00001_hr` | `data\processed\multi_record\00001_hr\00001_hr_preprocessed.npz` | `(5000, 12)` | 500 Hz | 12 | NORM — normal ECG |
| `00002_hr` | `data\processed\multi_record\00002_hr\00002_hr_preprocessed.npz` | `(5000, 12)` | 500 Hz | 12 | NORM — normal ECG |
| `00003_hr` | `data\processed\multi_record\00003_hr\00003_hr_preprocessed.npz` | `(5000, 12)` | 500 Hz | 12 | NORM — normal ECG |
| `00004_hr` | `data\processed\multi_record\00004_hr\00004_hr_preprocessed.npz` | `(5000, 12)` | 500 Hz | 12 | NORM — normal ECG |
| `00005_hr` | `data\processed\multi_record\00005_hr\00005_hr_preprocessed.npz` | `(5000, 12)` | 500 Hz | 12 | NORM — normal ECG |
| `00006_hr` | `data\processed\multi_record\00006_hr\00006_hr_preprocessed.npz` | `(5000, 12)` | 500 Hz | 12 | NORM — normal ECG |
| `00008_hr` | `data\processed\multi_record\00008_hr\00008_hr_preprocessed.npz` | `(5000, 12)` | 500 Hz | 12 | IMI (MI) — inferior myocardial infarction |
| `00010_hr` | `data\processed\multi_record\00010_hr\00010_hr_preprocessed.npz` | `(5000, 12)` | 500 Hz | 12 | NORM — normal ECG |
| `00011_hr` | `data\processed\multi_record\00011_hr\00011_hr_preprocessed.npz` | `(5000, 12)` | 500 Hz | 12 | NORM — normal ECG |
| `00022_hr` | `data\processed\multi_record\00022_hr\00022_hr_preprocessed.npz` | `(5000, 12)` | 500 Hz | 12 | NDT (STTC) — non-diagnostic T abnormalities |
| `00030_hr` | `data\processed\multi_record\00030_hr\00030_hr_preprocessed.npz` | `(5000, 12)` | 500 Hz | 12 | LVH (HYP) — left ventricular hypertrophy |
| `00032_hr` | `data\processed\multi_record\00032_hr\00032_hr_preprocessed.npz` | `(5000, 12)` | 500 Hz | 12 | LPFB (CD) — left posterior fascicular block |

Original SCP codes and mapped diagnostic labels are available in the combined feature dataset; labels are not limited to the superclass names shown above.

## Combined datasets

- Extracted feature CSV: `data\processed\multi_record\combined_feature_dataset.csv`
- Record reliability CSV: `data\processed\multi_record\combined_reliability_report.csv`

Both files contain one row per ECG record (12 rows). The feature dataset includes record identifiers, sampling metadata, features, original SCP codes, and mapped diagnostic labels. The reliability report contains one record-level reliability score per record and the associated diagnostic metadata.

## ECG dataset loader

- Loader module: `src\ecg_loader.py`
- Public function: `load_ecg_record(record_path, dataset_dir, return_units=False)`
- Default PTB-XL root: `data\raw\ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1`
- The loader uses WFDB to read the `.hea` and `.dat` files under `records500`.
- The multi-record runner in `src\multi_record_pipeline.py` obtains each `filename_hr` from PTB-XL metadata and calls `ecg_loader.load_ecg_record()` with the dataset root. It reads raw recordings and writes processed outputs into the per-record folders listed above.

Example from the project root:

```python
from src.ecg_loader import DEFAULT_DATASET_DIR, load_ecg_record

signal, fs, lead_names = load_ecg_record(
    record_path="records500/00000/00001_hr",
    dataset_dir=DEFAULT_DATASET_DIR,
)
```

For Member 2, the already-preprocessed arrays can instead be loaded from the per-record NPZ files; the combined feature and reliability CSVs are ready for record-level joining by `record_id`.
