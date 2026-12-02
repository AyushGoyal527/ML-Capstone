"""Module F: Task-Isolated Model Comparison & Evaluation Dashboard."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    silhouette_score,
)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from modules.preprocessing import build_preprocessor, split_dataset
from utils.helpers import detect_column_types, infer_problem_type, validate_feature_target_selection


def compare_classification_models(
    df: pd.DataFrame,
    features: List[str],
    target: str,
    test_size: float = 0.2,
    knn_k: int = 5,
    max_depth: int = 5,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Compare Classification algorithms strictly using classification metrics."""
    validate_feature_target_selection(df, features, target)
    if infer_problem_type(df[target]) != "Classification":
        raise ValueError(
            f"Target '{target}' appears continuous. Switch Task Type to Regression or pick a categorical target."
        )

    X_train, X_test, y_train, y_test = split_dataset(
        df, features=features, target=target, test_size=test_size, random_state=random_state, stratify=True
    )
    le = LabelEncoder()
    y_tr = le.fit_transform(y_train.astype(str))
    y_te = le.transform(y_test.astype(str))
    avg_mode = "binary" if len(le.classes_) == 2 else "weighted"

    num_cols, cat_cols = detect_column_types(X_train)
    models = {
        "Logistic Regression": ("StandardScaler", LogisticRegression(max_iter=1000, random_state=random_state)),
        f"KNN (k={min(knn_k, len(X_train))})": ("StandardScaler", KNeighborsClassifier(n_neighbors=min(knn_k, len(X_train)))),
        f"Decision Tree (depth={max_depth})": ("None", DecisionTreeClassifier(max_depth=max_depth, random_state=random_state)),
    }

    rows = []
    for name, (scaler_opt, est) in models.items():
        pipe = Pipeline([("prep", build_preprocessor(num_cols, cat_cols, scaling=scaler_opt)), ("model", est)])
        pipe.fit(X_train, y_tr)
        preds = pipe.predict(X_test)
        rows.append(
            {
                "Model": name,
                "Accuracy": round(float(accuracy_score(y_te, preds)), 4),
                "Precision": round(float(precision_score(y_te, preds, average=avg_mode, zero_division=0)), 4),
                "Recall": round(float(recall_score(y_te, preds, average=avg_mode, zero_division=0)), 4),
                "F1-Score": round(float(f1_score(y_te, preds, average=avg_mode, zero_division=0)), 4),
            }
        )

    results_df = pd.DataFrame(rows).sort_values(by="F1-Score", ascending=False).reset_index(drop=True)
    return {"task": "Classification", "results_df": results_df, "best_model": results_df.iloc[0]["Model"]}


def compare_regression_models(
    df: pd.DataFrame,
    features: List[str],
    target: str,
    test_size: float = 0.2,
    knn_k: int = 5,
    max_depth: int = 5,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Compare Regression algorithms strictly using regression error and fit metrics."""
    validate_feature_target_selection(df, features, target)
    if not pd.api.types.is_numeric_dtype(df[target]):
        raise ValueError(f"Target '{target}' must be numeric for Regression evaluation.")

    X_train, X_test, y_train, y_test = split_dataset(
        df, features=features, target=target, test_size=test_size, random_state=random_state, stratify=False
    )
    y_tr = y_train.astype(float).to_numpy()
    y_te = y_test.astype(float).to_numpy()

    num_cols, cat_cols = detect_column_types(X_train)
    models = {
        "Linear Regression": ("StandardScaler", LinearRegression()),
        f"KNN Regressor (k={min(knn_k, len(X_train))})": ("StandardScaler", KNeighborsRegressor(n_neighbors=min(knn_k, len(X_train)))),
        f"Decision Tree Regressor (depth={max_depth})": ("None", DecisionTreeRegressor(max_depth=max_depth, random_state=random_state)),
    }

    rows = []
    for name, (scaler_opt, est) in models.items():
        pipe = Pipeline([("prep", build_preprocessor(num_cols, cat_cols, scaling=scaler_opt)), ("model", est)])
        pipe.fit(X_train, y_tr)
        preds = pipe.predict(X_test)
        mse = float(mean_squared_error(y_te, preds))
        rows.append(
            {
                "Model": name,
                "MAE": round(float(mean_absolute_error(y_te, preds)), 4),
                "MSE": round(mse, 4),
                "RMSE": round(float(np.sqrt(mse)), 4),
                "R² Score": round(float(r2_score(y_te, preds)), 4),
            }
        )

    results_df = pd.DataFrame(rows).sort_values(by="R² Score", ascending=False).reset_index(drop=True)
    return {"task": "Regression", "results_df": results_df, "best_model": results_df.iloc[0]["Model"]}


def compare_clustering_models(
    df: pd.DataFrame,
    features: List[str],
    n_clusters: int = 3,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Compare Unsupervised Clustering algorithms using Silhouette Score and cluster validity indices."""
    validate_feature_target_selection(df, features, target=None)
    non_num = [c for c in features if not pd.api.types.is_numeric_dtype(df[c])]
    if non_num:
        raise ValueError(f"Clustering comparison requires numeric features. Invalid: {non_num}")
    if n_clusters < 2 or n_clusters >= len(df):
        raise ValueError(f"n_clusters must be between 2 and {len(df) - 1}.")

    X = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(df[features]))
    models = {
        "K-Means": KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state),
        "Hierarchical (Ward)": AgglomerativeClustering(n_clusters=n_clusters, linkage="ward"),
        "Hierarchical (Complete)": AgglomerativeClustering(n_clusters=n_clusters, linkage="complete"),
        "Hierarchical (Average)": AgglomerativeClustering(n_clusters=n_clusters, linkage="average"),
    }

    rows = []
    for name, est in models.items():
        labels = est.fit_predict(X)
        rows.append(
            {
                "Model": name,
                "Silhouette Score": round(float(silhouette_score(X, labels)), 4),
                "Calinski-Harabasz": round(float(calinski_harabasz_score(X, labels)), 2),
                "Davies-Bouldin": round(float(davies_bouldin_score(X, labels)), 4),
            }
        )

    results_df = pd.DataFrame(rows).sort_values(by="Silhouette Score", ascending=False).reset_index(drop=True)
    return {"task": "Clustering", "results_df": results_df, "best_model": results_df.iloc[0]["Model"]}
