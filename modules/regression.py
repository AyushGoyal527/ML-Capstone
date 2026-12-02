"""Module B: Dedicated Linear Regression Analysis."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

from modules.preprocessing import build_preprocessor, split_dataset
from utils.helpers import detect_column_types, validate_feature_target_selection


def run_regression_analysis(
    df: pd.DataFrame,
    features: List[str],
    target: str,
    test_size: float = 0.2,
    random_state: int = 42,
    scaling: str = "StandardScaler",
) -> Dict[str, Any]:
    """Fit Linear Regression on selected features and return metrics, coefficients, and predictions."""
    validate_feature_target_selection(df, features, target)
    if not pd.api.types.is_numeric_dtype(df[target]):
        raise ValueError(f"Target variable '{target}' must be numeric for Linear Regression.")

    X_train, X_test, y_train, y_test = split_dataset(
        df, features=features, target=target, test_size=test_size, random_state=random_state, stratify=False
    )

    num_cols, cat_cols = detect_column_types(X_train)
    preprocessor = build_preprocessor(num_cols, cat_cols, scaling=scaling)
    pipeline = Pipeline([("preprocessor", preprocessor), ("model", LinearRegression())])

    y_train_arr = y_train.astype(float).to_numpy()
    y_test_arr = y_test.astype(float).to_numpy()

    pipeline.fit(X_train, y_train_arr)
    y_pred = pipeline.predict(X_test)

    mse = float(mean_squared_error(y_test_arr, y_pred))
    metrics = {
        "MAE": float(mean_absolute_error(y_test_arr, y_pred)),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "R² Score": float(r2_score(y_test_arr, y_pred)),
    }

    # Extract feature names and coefficients cleanly
    model: LinearRegression = pipeline.named_steps["model"]
    feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out().tolist()
    clean_names = [name.split("__", 1)[-1] for name in feature_names]
    coef_df = pd.DataFrame(
        {"Feature": clean_names, "Coefficient": np.round(model.coef_, 5)}
    ).sort_values(by="Coefficient", key=lambda s: s.abs(), ascending=False)

    pred_df = pd.DataFrame(
        {
            "Actual": np.round(y_test_arr, 4),
            "Predicted": np.round(y_pred, 4),
            "Residual": np.round(y_test_arr - y_pred, 4),
        },
        index=X_test.index,
    )

    return {
        "pipeline": pipeline,
        "metrics": metrics,
        "intercept": float(model.intercept_),
        "coef_df": coef_df,
        "X_test": X_test,
        "y_test": y_test_arr,
        "y_pred": y_pred,
        "predictions_df": pd.concat([X_test, pred_df], axis=1),
        "is_univariate": len(features) == 1 and len(num_cols) == 1 and not cat_cols,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
    }
