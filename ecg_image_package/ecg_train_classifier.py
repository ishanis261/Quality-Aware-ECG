"""
Reliability-weighted baseline classifier for a patient-level ECG feature table.

Input CSV: one row per patient, with:
  patient_id, label, plus numeric ECG feature columns.
label must contain the ground-truth class (e.g. Normal, LBBB, AF).
Do not train on machine-generated interpretations as ground truth.

Optional quality column:
  reliability_score between 0 and 1. This becomes sample_weight.
If you do not have a validated reliability score, omit it; the script uses
uniform weights. Split by patient, never by individual beat/lead from same
patient. For multiple images per patient, use GroupShuffleSplit instead.
"""
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, balanced_accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder
import joblib

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--label", default="label")
    p.add_argument("--patient-id", default="patient_id")
    p.add_argument("--quality-column", default="reliability_score")
    p.add_argument("--out", default="ecg_classifier")
    args = p.parse_args()
    df = pd.read_csv(args.csv)
    for col in [args.label, args.patient_id]:
        if col not in df:
            raise ValueError(f"Missing required column: {col}")
    y_raw = df[args.label].astype(str)
    groups = df[args.patient_id].astype(str)
    exclude = {args.label, args.patient_id}
    weights = None
    if args.quality_column in df:
        weights = pd.to_numeric(df[args.quality_column], errors="coerce").fillna(0.5).clip(0,1).to_numpy()
        exclude.add(args.quality_column)
    X = df.drop(columns=list(exclude), errors="ignore").select_dtypes(include=[np.number])
    if X.shape[1] == 0:
        raise ValueError("No numeric feature columns found.")
    # Patient-level split. Each patient must occur in only one partition.
    unique_patients = groups.drop_duplicates()
    train_ids, test_ids = train_test_split(unique_patients, test_size=0.2, random_state=42)
    train_mask = groups.isin(set(train_ids))
    test_mask = groups.isin(set(test_ids))
    if set(groups[train_mask]).intersection(set(groups[test_mask])):
        raise RuntimeError("Patient leakage detected.")
    enc = LabelEncoder()
    y = enc.fit_transform(y_raw)
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("rf", RandomForestClassifier(n_estimators=500, class_weight="balanced",
                                     random_state=42, min_samples_leaf=2,
                                     n_jobs=-1))
    ])
    fit_params = {}
    if weights is not None:
        fit_params["rf__sample_weight"] = weights[train_mask.to_numpy()]
    model.fit(X.loc[train_mask], y[train_mask], **fit_params)
    pred = model.predict(X.loc[test_mask])
    report = classification_report(y[test_mask], pred, target_names=enc.classes_,
                                   output_dict=True, zero_division=0)
    result = {
        "balanced_accuracy": float(balanced_accuracy_score(y[test_mask], pred)),
        "macro_f1": float(f1_score(y[test_mask], pred, average="macro")),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(y[test_mask], pred).tolist(),
        "classes": enc.classes_.tolist(),
        "features": X.columns.tolist(),
        "n_patients": int(groups.nunique()),
        "n_train_rows": int(train_mask.sum()),
        "n_test_rows": int(test_mask.sum()),
        "quality_weighting_used": weights is not None
    }
    import os
    os.makedirs(args.out, exist_ok=True)
    joblib.dump({"model": model, "label_encoder": enc, "feature_columns": X.columns.tolist()},
                f"{args.out}/ecg_rf_model.joblib")
    with open(f"{args.out}/evaluation.json", "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({k:v for k,v in result.items() if k != "classification_report"}, indent=2))
    print(f"Saved model and evaluation in {args.out}/")

if __name__ == "__main__":
    main()
