# CNN evaluation and verification report

## Scope

Read-only audit of the saved full-dataset CNN run. No retraining, checkpoint modification, fold modification, or test-data tuning was performed.

## Findings

- The saved checkpoint is internally consistent with the training report: 12 leads, 5 classes (`NORM, MI, STTC, HYP, CD`), 500 Hz, 5,000 samples, 350,661 parameters, best validation epoch 8, and split sizes 17,084 / 2,146 / 2,158.
- The official PTB-XL folds were used as intended: folds 1–8 train, 9 validation, 10 test. Patient overlap is zero for every split pair.
- The report and per-label CSV agree with the reported test metrics: macro-F1 0.7130 and macro-AUROC 0.9134. These are dataset evaluation metrics, not clinical accuracy claims.
- All 21,799 metadata rows have nonempty `scp_codes`. Exactly 411 are excluded because none of their SCP codes maps to one of the five requested diagnostic superclasses in the official `scp_statements.csv`. They are not missing-waveform records. Their exact IDs, folds, patients, filenames, codes, and reason are in `excluded_records.csv`.
- The 411 exclusions occur across folds 1–10, so the reported split sizes are the labeled subset of PTB-XL, not all metadata rows.
- Raw 500 Hz header files exist for all 21,799 metadata records. The current workspace contains only 12 cached preprocessed NPZ files; therefore the exact full-run waveform cache/path cannot be reconstructed from the current workspace, although the saved report/checkpoint are consistent with the claimed run.

## HYP and overfitting

- Test HYP F1 is 0.4252, with precision 0.3240, sensitivity 0.6183, AUROC 0.8284, and 262 positive test records. The dominant threshold-0.5 issue is false positives (338 FP versus 162 TP).
- On the untouched validation fold only, a 0.68 grid threshold gave HYP F1 0.4981 versus 0.4644 at 0.50. This is a candidate for a future fixed operating point; it must be selected and frozen before any final test evaluation. The full sweep is in `validation_hyp_threshold_sweep.csv`.
- Training loss fell from 0.7242 to 0.4653 while validation macro-F1 peaked at epoch 8. This is compatible with mild overfitting, but train F1/AUROC were not saved, so a train–validation metric gap cannot be quantified.

## Code/data issues to address later

- The full training implementation uses `AdamW` with weight decay, while the stated configuration says `Adam`; the checkpoint does not store optimizer state, so the optimizer used for the completed run cannot be independently proven from the artifact.
- `predict_ecg.py` successfully loads the checkpoint and produces predictions from the default real NPZ, but its final note incorrectly calls this a “12-record smoke-test model.” That note is stale relative to the full-dataset report.
- The training report does not record the exact raw dataset path, preprocessing source, positive weights, optimizer settings, or threshold. Future runs should persist these provenance fields.

## Recommended next steps

1. Preserve the current checkpoint and test report as the baseline.
2. Using validation only, compare class-specific thresholds, HYP-positive weighting, and calibrated probabilities; freeze choices before one final test evaluation.
3. Add train-set metrics and per-epoch per-class validation metrics to distinguish overfitting from threshold effects.
4. Re-run the baseline only if exact provenance (dataset version/path, preprocessing cache, optimizer) must be reproduced; do not alter official folds.
