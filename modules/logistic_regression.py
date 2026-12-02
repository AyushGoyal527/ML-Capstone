"""Module C: Dedicated Binary Logistic Regression with Threshold Tuning & Sigmoid Analysis."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from modules.preprocessing import build_preprocessor, split_dataset
from utils.helpers import detect_column_types, validate_feature_target_selection


def train_binary_logistic_model(
    df: pd.DataFrame,
    features: List[str],
    target: str,
    positive_class: Optional[str] = None,
    test_size: float = 0.2,
    random_state: int = 42,
    c_reg: float = 1.0,
) -> Dict[str, Any]:
    """
    Train a binary Logistic Regression classifier using a leakage-free Pipeline.
    If the target has >2 classes, treats `positive_class` vs Rest cleanly.
    """
    validate_feature_target_selection(df, features, target)
    clean_df = df.dropna(subset=[target]).copy()
    unique_vals = clean_df[target].astype(str).unique().tolist()
    if len(unique_vals) < 2:
        raise ValueError("Target column must contain at least 2 distinct classes.")

    if positive_class is None:
        positive_class = str(sorted(unique_vals)[0])

    # Create explicit binary target 1 for positive_class, 0 otherwise
    binary_target = (clean_df[target].astype(str) == str(positive_class)).astype(int)
    work_df = clean_df[features].copy()
    work_df["__binary_target__"] = binary_target

    X_train, X_test, y_train, y_test = split_dataset(
        work_df,
        features=features,
        target="__binary_target__",
        test_size=test_size,
        random_state=random_state,
        stratify=True,
    )

    num_cols, cat_cols = detect_column_types(X_train)
    preprocessor = build_preprocessor(num_cols, cat_cols, scaling="StandardScaler")
    pipeline = Pipeline(
        [
            ("preprocessor", preprocessor),
            ("model", LogisticRegression(C=c_reg, max_iter=1000, random_state=random_state)),
        ]
    )
    pipeline.fit(X_train, y_train)

    y_prob = pipeline.predict_proba(X_test)[:, 1]
    z_scores = pipeline.decision_function(X_test)
    neg_label = (
        [v for v in unique_vals if str(v) != str(positive_class)][0]
        if len(unique_vals) == 2
        else f"Not {positive_class}"
    )

    return {
        "pipeline": pipeline,
        "X_test": X_test,
        "y_test": y_test.to_numpy(),
        "y_prob": y_prob,
        "z_scores": z_scores,
        "positive_label": str(positive_class),
        "negative_label": str(neg_label),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
    }


def evaluate_at_threshold(model_bundle: Dict[str, Any], threshold: float = 0.5) -> Dict[str, Any]:
    """Compute classification metrics, confusion matrix, and probability table at any threshold."""
    y_test = model_bundle["y_test"]
    y_prob = model_bundle["y_prob"]
    y_pred = (y_prob >= threshold).astype(int)

    roc_auc = float(roc_auc_score(y_test, y_prob)) if len(np.unique(y_test)) == 2 else float("nan")
    metrics = {
        "Accuracy": float(accuracy_score(y_test, y_pred)),
        "Precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "F1-Score": float(f1_score(y_test, y_pred, zero_division=0)),
        "ROC-AUC": roc_auc,
    }
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    pos_lbl = model_bundle["positive_label"]
    neg_lbl = model_bundle["negative_label"]
    prob_df = model_bundle["X_test"].copy()
    prob_df["Actual Class"] = np.where(y_test == 1, pos_lbl, neg_lbl)
    prob_df["Predicted Prob P(y=1)"] = np.round(y_prob, 4)
    prob_df["Predicted Class"] = np.where(y_pred == 1, pos_lbl, neg_lbl)
    prob_df["Correct"] = y_test == y_pred

    return {
        "metrics": metrics,
        "confusion_matrix": cm,
        "class_names": [neg_lbl, pos_lbl],
        "prob_df": prob_df,
    }
