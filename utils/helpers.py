"""Helper utilities for dataset loading, schema detection, and safe ML validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.datasets import (
    load_breast_cancer,
    load_diabetes,
    load_iris,
    load_wine,
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = BASE_DIR / "datasets"

BUILTIN_DATASETS: Dict[str, Dict[str, Any]] = {
    "Iris (Classification)": {
        "key": "iris",
        "task": "Classification (Multiclass)",
        "target": "species",
        "description": "150 iris flower samples across 3 species with 4 petal/sepal measurements.",
    },
    "Diabetes (Regression)": {
        "key": "diabetes",
        "task": "Regression",
        "target": "disease_progression",
        "description": "442 diabetes patients with 10 baseline physiological features predicting disease progression.",
    },
    "Breast Cancer (Binary Classification)": {
        "key": "breast_cancer",
        "task": "Classification (Binary)",
        "target": "diagnosis",
        "description": "569 tumor samples (malignant vs benign) with 30 cell nucleus measurements.",
    },
    "Wine (Classification)": {
        "key": "wine",
        "task": "Classification (Multiclass)",
        "target": "cultivar",
        "description": "178 Italian wine samples across 3 cultivars with 13 chemical composition features.",
    },
    "Customer Churn Sample (Dirty / Mixed Types)": {
        "key": "sample_dirty_customers",
        "task": "Preprocessing & Classification",
        "target": "churn",
        "description": "Synthetic customer dataset with missing values, duplicates, and categorical columns for preprocessing demos.",
    },
}


def load_builtin_dataset(name: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load one of the built-in Scikit-learn or bundled sample datasets."""
    meta = BUILTIN_DATASETS[name]
    key = meta["key"]

    if key == "iris":
        bunch = load_iris(as_frame=True)
        df = bunch.frame.copy()
        target_names = dict(enumerate(bunch.target_names))
        df["species"] = df["target"].map(target_names)
        df = df.drop(columns=["target"])
    elif key == "diabetes":
        bunch = load_diabetes(as_frame=True)
        df = bunch.frame.copy()
        df = df.rename(columns={"target": "disease_progression"})
    elif key == "breast_cancer":
        bunch = load_breast_cancer(as_frame=True)
        df = bunch.frame.copy()
        target_names = dict(enumerate(bunch.target_names))
        df["diagnosis"] = df["target"].map(target_names)
        df = df.drop(columns=["target"])
    elif key == "wine":
        bunch = load_wine(as_frame=True)
        df = bunch.frame.copy()
        target_names = dict(enumerate(bunch.target_names))
        df["cultivar"] = df["target"].map(target_names)
        df = df.drop(columns=["target"])
    elif key == "sample_dirty_customers":
        csv_path = DATASETS_DIR / "sample_dirty_customers.csv"
        df = pd.read_csv(csv_path)
    else:
        raise ValueError(f"Unknown built-in dataset: {name}")

    return df, meta


def load_uploaded_csv(uploaded_file: Any) -> pd.DataFrame:
    """Safely parse an uploaded CSV file into a non-empty DataFrame."""
    try:
        df = pd.read_csv(uploaded_file)
    except UnicodeDecodeError:
        uploaded_file.seek(0)
        df = pd.read_csv(uploaded_file, encoding="latin-1")
    except Exception as exc:
        raise ValueError(f"Could not read CSV file: {exc}") from exc

    if df.empty or df.shape[1] < 2:
        raise ValueError("Uploaded CSV must contain at least 1 row and 2 columns.")
    return df


def detect_column_types(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """Automatically classify DataFrame columns into numeric and categorical lists."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in df.columns if c not in numeric_cols]
    return numeric_cols, categorical_cols


def infer_problem_type(series: pd.Series) -> str:
    """Infer whether a target column is suited for Classification or Regression."""
    if not pd.api.types.is_numeric_dtype(series):
        return "Classification"
    n_unique = series.dropna().nunique()
    if n_unique <= 15 and (series.dropna() % 1 == 0).all():
        return "Classification"
    return "Regression"


def get_dataset_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute summary statistics for display in overview cards and explorer."""
    num_cols, cat_cols = detect_column_types(df)
    return {
        "rows": int(df.shape[0]),
        "cols": int(df.shape[1]),
        "numeric_cols": num_cols,
        "categorical_cols": cat_cols,
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "memory_kb": round(df.memory_usage(deep=True).sum() / 1024.0, 2),
    }


def validate_feature_target_selection(
    df: pd.DataFrame, features: List[str], target: Optional[str] = None
) -> None:
    """Validate that features and target exist, are non-empty, and do not overlap."""
    if not features:
        raise ValueError("Please select at least one input feature.")
    missing_cols = [c for c in features if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Selected features not found in dataset: {missing_cols}")
    if target is not None:
        if target not in df.columns:
            raise ValueError(f"Target column '{target}' not found in dataset.")
        if target in features:
            raise ValueError("Target column cannot also be included in input features.")
        if df[target].dropna().empty:
            raise ValueError("Target column contains only missing values.")
