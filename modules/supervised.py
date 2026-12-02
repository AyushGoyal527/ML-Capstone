"""Module A: Supervised Learning (Linear Regression, Logistic Regression, KNN, Decision Tree)."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

from modules.preprocessing import build_preprocessor, split_dataset
from utils.helpers import detect_column_types, infer_problem_type, validate_feature_target_selection

SUPERVISED_ALGORITHMS = [
    "Linear Regression",
    "Logistic Regression",
    "K-Nearest Neighbors (KNN)",
    "Decision Tree Classification",
]


def run_supervised_experiment(
    df: pd.DataFrame,
    features: List[str],
    target: str,
    algorithm: str,
    test_size: float = 0.2,
    random_state: int = 42,
    scale_features: bool = True,
    knn_k: int = 5,
    max_depth: int = 5,
) -> Dict[str, Any]:
    """Train and evaluate a supervised model inside a leakage-free scikit-learn Pipeline."""
    validate_feature_target_selection(df, features, target)
    inferred_task = infer_problem_type(df[target])

    if algorithm == "Linear Regression" and inferred_task == "Classification":
        if not pd.api.types.is_numeric_dtype(df[target]):
            raise ValueError(
                f"Linear Regression requires a numeric target, but '{target}' is categorical. "
                "Select a Classification algorithm or a numeric target."
            )

    if algorithm in ("Logistic Regression", "Decision Tree Classification") and inferred_task == "Regression":
        raise ValueError(
            f"{algorithm} requires a categorical or discrete class target, "
            f"but '{target}' looks continuous. Try Linear Regression or KNN."
        )

    is_classification = algorithm in ("Logistic Regression", "Decision Tree Classification") or (
        algorithm == "K-Nearest Neighbors (KNN)" and inferred_task == "Classification"
    )

    X_train, X_test, y_train, y_test = split_dataset(
        df,
        features=features,
        target=target,
        test_size=test_size,
        random_state=random_state,
        stratify=is_classification,
    )

    num_cols, cat_cols = detect_column_types(X_train)
    scaling_choice = "StandardScaler" if (scale_features and algorithm != "Decision Tree Classification") else "None"
    preprocessor = build_preprocessor(num_cols, cat_cols, scaling=scaling_choice)

    label_encoder = None
    class_names: List[str] = []
    if is_classification:
        label_encoder = LabelEncoder()
        y_train_fit = label_encoder.fit_transform(y_train.astype(str))
        y_test_eval = label_encoder.transform(y_test.astype(str))
        class_names = [str(c) for c in label_encoder.classes_]
    else:
        y_train_fit = y_train.astype(float).to_numpy()
        y_test_eval = y_test.astype(float).to_numpy()

    if algorithm == "Linear Regression":
        estimator = LinearRegression()
    elif algorithm == "Logistic Regression":
        estimator = LogisticRegression(max_iter=1000, random_state=random_state)
    elif algorithm == "K-Nearest Neighbors (KNN)":
        effective_k = min(knn_k, len(X_train))
        estimator = (
            KNeighborsClassifier(n_neighbors=effective_k)
            if is_classification
            else KNeighborsRegressor(n_neighbors=effective_k)
        )
    elif algorithm == "Decision Tree Classification":
        estimator = DecisionTreeClassifier(max_depth=max_depth, random_state=random_state)
    else:
        raise ValueError(f"Unsupported algorithm: {algorithm}")

    pipeline = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
    pipeline.fit(X_train, y_train_fit)
    y_pred = pipeline.predict(X_test)

    if is_classification:
        avg_mode = "binary" if len(class_names) == 2 else "weighted"
        metrics = {
            "Accuracy": float(accuracy_score(y_test_eval, y_pred)),
            "Precision": float(precision_score(y_test_eval, y_pred, average=avg_mode, zero_division=0)),
            "Recall": float(recall_score(y_test_eval, y_pred, average=avg_mode, zero_division=0)),
            "F1-Score": float(f1_score(y_test_eval, y_pred, average=avg_mode, zero_division=0)),
        }
        cm = confusion_matrix(y_test_eval, y_pred)
        pred_labels = label_encoder.inverse_transform(y_pred)
        actual_labels = y_test.astype(str).to_numpy()
        pred_df = pd.DataFrame(
            {
                "Actual": actual_labels,
                "Predicted": pred_labels,
                "Match": actual_labels == pred_labels,
            },
            index=X_test.index,
        )
        if hasattr(pipeline, "predict_proba"):
            probs = pipeline.predict_proba(X_test)
            pred_df["Confidence"] = np.round(np.max(probs, axis=1), 4)

        return {
            "task": "Classification",
            "algorithm": algorithm,
            "pipeline": pipeline,
            "metrics": metrics,
            "confusion_matrix": cm,
            "class_names": class_names,
            "predictions_df": pd.concat([X_test, pred_df], axis=1),
            "train_rows": len(X_train),
            "test_rows": len(X_test),
        }

    # Regression output
    mse = float(mean_squared_error(y_test_eval, y_pred))
    metrics = {
        "MAE": float(mean_absolute_error(y_test_eval, y_pred)),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "R² Score": float(r2_score(y_test_eval, y_pred)),
    }
    pred_df = pd.DataFrame(
        {
            "Actual": np.round(y_test_eval, 4),
            "Predicted": np.round(y_pred, 4),
            "Absolute Error": np.round(np.abs(y_test_eval - y_pred), 4),
        },
        index=X_test.index,
    )
    return {
        "task": "Regression",
        "algorithm": algorithm,
        "pipeline": pipeline,
        "metrics": metrics,
        "y_test": y_test_eval,
        "y_pred": y_pred,
        "predictions_df": pd.concat([X_test, pred_df], axis=1),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
    }
