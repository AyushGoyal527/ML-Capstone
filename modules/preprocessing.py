"""Module E: Data Preprocessing, Encoding, Scaling, and Leakage-Safe Splitting."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    LabelEncoder,
    MinMaxScaler,
    Normalizer,
    OneHotEncoder,
    StandardScaler,
)

from utils.helpers import detect_column_types


def build_preprocessor(
    numeric_cols: List[str],
    categorical_cols: List[str],
    num_impute_strategy: str = "median",
    cat_impute_strategy: str = "most_frequent",
    scaling: str = "StandardScaler",
) -> ColumnTransformer:
    """Build a scikit-learn ColumnTransformer that fits strictly on training data to avoid leakage."""
    num_steps: List[Tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy=num_impute_strategy))
    ]
    if scaling == "StandardScaler":
        num_steps.append(("scaler", StandardScaler()))
    elif scaling == "MinMaxScaler":
        num_steps.append(("scaler", MinMaxScaler()))
    elif scaling == "L2 Normalizer":
        num_steps.append(("scaler", Normalizer()))

    transformers = []
    if numeric_cols:
        transformers.append(("num", Pipeline(num_steps), numeric_cols))
    if categorical_cols:
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy=cat_impute_strategy)),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, categorical_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def split_dataset(
    df: pd.DataFrame,
    features: List[str],
    target: str,
    test_size: float = 0.2,
    random_state: int = 42,
    stratify: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split DataFrame into train/test sets while dropping rows with missing target values."""
    clean_df = df.dropna(subset=[target]).copy()
    X = clean_df[features]
    y = clean_df[target]

    strat_arg = y if (stratify and y.nunique() > 1 and y.value_counts().min() >= 2) else None
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=strat_arg
    )


def apply_dataset_cleaning(
    df: pd.DataFrame,
    drop_duplicates: bool = True,
    num_impute: str = "median",
    cat_impute: str = "most_frequent",
    encoding_method: str = "One-Hot Encoding",
    scaling_method: str = "Standardization (Z-Score)",
    exclude_cols: List[str] | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Apply interactive dataset preprocessing steps and return before/after DataFrames and audit stats.
    Note: For model training, scalers/imputers are re-fitted strictly inside train-only Pipelines.
    """
    exclude_cols = exclude_cols or []
    before_df = df.copy()
    work_df = df.copy()

    rows_before = len(work_df)
    dups_removed = 0
    if drop_duplicates:
        work_df = work_df.drop_duplicates().reset_index(drop=True)
        dups_removed = rows_before - len(work_df)

    feature_cols = [c for c in work_df.columns if c not in exclude_cols]
    num_cols, cat_cols = detect_column_types(work_df[feature_cols])

    missing_before = int(before_df.isna().sum().sum())

    # Impute missing values
    if num_cols and num_impute != "none":
        if num_impute == "drop_rows":
            work_df = work_df.dropna(subset=num_cols).reset_index(drop=True)
        else:
            imputer = SimpleImputer(strategy=num_impute)
            work_df[num_cols] = imputer.fit_transform(work_df[num_cols])

    if cat_cols and cat_impute != "none":
        if cat_impute == "drop_rows":
            work_df = work_df.dropna(subset=cat_cols).reset_index(drop=True)
        else:
            fill_val = "Missing" if cat_impute == "constant" else None
            strategy = "constant" if cat_impute == "constant" else "most_frequent"
            imputer = SimpleImputer(strategy=strategy, fill_value=fill_val)
            work_df[cat_cols] = imputer.fit_transform(work_df[cat_cols])

    # Encode categorical features
    encoded_cols_added = 0
    if cat_cols and encoding_method != "None":
        if encoding_method == "Label Encoding":
            for col in cat_cols:
                le = LabelEncoder()
                work_df[col] = le.fit_transform(work_df[col].astype(str))
            encoded_cols_added = len(cat_cols)
        elif encoding_method == "One-Hot Encoding":
            ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
            encoded_arr = ohe.fit_transform(work_df[cat_cols].astype(str))
            encoded_names = ohe.get_feature_names_out(cat_cols).tolist()
            encoded_df = pd.DataFrame(encoded_arr, columns=encoded_names, index=work_df.index)
            work_df = pd.concat([work_df.drop(columns=cat_cols), encoded_df], axis=1)
            encoded_cols_added = len(encoded_names)

    # Scale numeric columns (excluding excluded target if specified)
    scale_cols = [c for c in num_cols if c in work_df.columns]
    if scale_cols and scaling_method != "None":
        if scaling_method == "Standardization (Z-Score)":
            scaler = StandardScaler()
            work_df[scale_cols] = scaler.fit_transform(work_df[scale_cols])
        elif scaling_method == "Min-Max Normalization [0, 1]":
            scaler = MinMaxScaler()
            work_df[scale_cols] = scaler.fit_transform(work_df[scale_cols])
        elif scaling_method == "L2 Row Normalization":
            scaler = Normalizer()
            work_df[scale_cols] = scaler.fit_transform(work_df[scale_cols])

    summary = {
        "rows_before": rows_before,
        "rows_after": len(work_df),
        "cols_before": before_df.shape[1],
        "cols_after": work_df.shape[1],
        "duplicates_removed": dups_removed,
        "missing_before": missing_before,
        "missing_after": int(work_df.isna().sum().sum()),
        "encoded_columns": encoded_cols_added,
        "scaled_columns": len(scale_cols) if scaling_method != "None" else 0,
    }
    return before_df, work_df, summary
