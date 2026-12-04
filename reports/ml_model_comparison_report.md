# CNN, Random Forest, and XGBoost comparison

Test metrics are evaluated on untouched PTB-XL fold 10. RF/XGBoost hyperparameters and class thresholds were selected using folds 1–8 plus fold 9 only.

| Model | Macro F1 | Micro F1 | Macro precision | Macro recall | Macro AUROC | Macro sensitivity | Macro specificity |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1d_cnn | 0.7130 | 0.7524 | 0.6537 | 0.7973 | 0.9134 | 0.7973 | 0.8617 |
| random_forest | 0.6458 | 0.6747 | 0.5968 | 0.7061 | 0.8611 | 0.7061 | 0.8372 |
| xgboost | 0.6684 | 0.7021 | 0.6405 | 0.7102 | 0.8780 | 0.7102 | 0.8558 |

These are dataset evaluation metrics, not clinical accuracy claims.
