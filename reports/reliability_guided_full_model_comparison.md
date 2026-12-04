# Full Reliability-Guided Model Comparison

Fold-10 test evaluation; reliability model tuning uses folds 1-8 and fold 9 only.

| Model | Macro F1 | Micro F1 | Macro AUROC | Macro sensitivity | Macro specificity |
|---|---:|---:|---:|---:|---:|
| 1d_cnn | 0.7130 | 0.7524 | 0.9134 | 0.7973 | 0.8617 |
| random_forest | 0.6458 | 0.6747 | 0.8611 | 0.7061 | 0.8372 |
| xgboost | 0.6684 | 0.7021 | 0.8780 | 0.7102 | 0.8558 |
| reliability_guided_full_xgboost | 0.6708 | 0.7011 | 0.8790 | 0.7113 | 0.8575 |
