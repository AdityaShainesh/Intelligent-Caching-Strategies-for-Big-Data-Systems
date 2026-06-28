"""
train_xgboost.py

Trains an XGBoost classifier to predict whether a query is worth caching
(`will_be_reused`) from the engineered execution-log features.

Run:
    python -m src.ml.train_xgboost
or:
    python src/ml/train_xgboost.py
"""

import os
import json

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)
import xgboost as xgb

from src.ml.feature_engineering import (
    load_logs,
    add_reuse_label,
    build_feature_matrix,
    time_aware_split,
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATA_PATH = os.path.join("logs", "ml_dataset.csv")
RESULTS_DIR = os.path.join("results", "reports")
MODEL_DIR = os.path.join("results", "models")

REUSE_WINDOW = 5       # lookahead horizon: "reused soon?" == the cache-this signal
                       # (window 5 -> ~47% positive on this workload; window 50
                       #  was ~99% positive and unlearnable)
TRAIN_FRAC = 0.8

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


def main():

    # --------------------------------------------------
    # LOAD + LABEL
    # --------------------------------------------------

    print(f"[STEP 1] Loading logs from {DATA_PATH}")
    df = load_logs(DATA_PATH)
    print(f"[INFO] Loaded {len(df)} rows, columns: {list(df.columns)}")

    print(f"[STEP 2] Building reuse label (window={REUSE_WINDOW})")
    df = add_reuse_label(df, window=REUSE_WINDOW)

    pos_rate = df["will_be_reused"].mean()
    print(f"[INFO] will_be_reused positive rate: {pos_rate:.3f} "
          f"({int(df['will_be_reused'].sum())}/{len(df)})")

    if pos_rate in (0.0, 1.0):
        print("[WARN] Label is degenerate (all one class). The workload has "
              "too few distinct queries to learn meaningful reuse. "
              "Increase query diversity in workload_generator.py.")

    # --------------------------------------------------
    # TIME-AWARE SPLIT (no future leakage)
    # --------------------------------------------------

    print(f"[STEP 3] Time-aware split (train_frac={TRAIN_FRAC})")
    train_df, test_df = time_aware_split(df, train_frac=TRAIN_FRAC)

    X_train, y_train, feat_names = build_feature_matrix(train_df)
    X_test, y_test, _ = build_feature_matrix(test_df)
    X_test = X_test.reindex(columns=feat_names, fill_value=-1.0)

    print(f"[INFO] Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"[INFO] Features: {feat_names}")

    # --------------------------------------------------
    # TRAIN
    # --------------------------------------------------

    print("[STEP 4] Training XGBoost classifier...")

    # Handle class imbalance.
    neg = int((y_train == 0).sum())
    pos = int((y_train == 1).sum())
    scale_pos_weight = (neg / pos) if pos > 0 else 1.0

    model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.9,
        colsample_bytree=0.9,
        eval_metric="logloss",
        scale_pos_weight=scale_pos_weight,
        n_jobs=-1,
        random_state=42,
    )

    model.fit(X_train, y_train)

    # --------------------------------------------------
    # EVALUATE
    # --------------------------------------------------

    print("[STEP 5] Evaluating...")

    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "positive_rate": float(pos_rate),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "reuse_window": REUSE_WINDOW,
    }

    # ROC-AUC needs both classes present in the test set.
    if len(np.unique(y_test)) > 1:
        y_proba = model.predict_proba(X_test)[:, 1]
        metrics["roc_auc"] = float(roc_auc_score(y_test, y_proba))
    else:
        metrics["roc_auc"] = None

    print("\n========== TEST METRICS ==========")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    print("\nConfusion matrix [ [TN FP] [FN TP] ]:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    # --------------------------------------------------
    # FEATURE IMPORTANCE
    # --------------------------------------------------

    importance = sorted(
        zip(feat_names, model.feature_importances_),
        key=lambda x: x[1],
        reverse=True,
    )
    print("Feature importance:")
    for name, imp in importance:
        print(f"  {name}: {imp:.4f}")

    # --------------------------------------------------
    # PERSIST
    # --------------------------------------------------

    model_path = os.path.join(MODEL_DIR, "xgboost_cache_model.json")
    model.save_model(model_path)

    report = {
        "metrics": metrics,
        "feature_importance": {n: float(i) for n, i in importance},
    }
    report_path = os.path.join(RESULTS_DIR, "xgboost_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n[DONE] Model saved to {model_path}")
    print(f"[DONE] Report saved to {report_path}")

    return metrics


if __name__ == "__main__":
    main()
