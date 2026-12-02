"""Module D2: Principal Component Analysis (PCA) & Explained Variance."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from utils.helpers import validate_feature_target_selection


def run_pca_analysis(
    df: pd.DataFrame,
    features: List[str],
    n_components: int = 2,
    standardize: bool = True,
    color_col: Optional[str] = None,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Fit PCA on numeric features and return projected components, variance ratios, and loadings."""
    validate_feature_target_selection(df, features, target=None)
    non_num = [c for c in features if not pd.api.types.is_numeric_dtype(df[c])]
    if non_num:
        raise ValueError(f"PCA requires numeric features. Non-numeric selected: {non_num}")
    if len(features) < 2:
        raise ValueError("Select at least 2 numeric features for PCA.")

    max_comp = min(len(features), len(df))
    n_components = min(max(2, n_components), max_comp)

    X = SimpleImputer(strategy="median").fit_transform(df[features])
    if standardize:
        X = StandardScaler().fit_transform(X)

    # Full PCA for complete scree/explained-variance overview
    full_pca = PCA(n_components=max_comp, random_state=random_state)
    full_pca.fit(X)

    pca = PCA(n_components=n_components, random_state=random_state)
    transformed = pca.fit_transform(X)

    pc_cols = [f"PC{i + 1}" for i in range(n_components)]
    pc_df = pd.DataFrame(transformed, columns=pc_cols, index=df.index)
    if color_col and color_col in df.columns:
        pc_df[color_col] = df[color_col].astype(str)

    loadings = pd.DataFrame(
        np.round(pca.components_.T, 4),
        index=features,
        columns=pc_cols,
    )

    return {
        "pc_df": pc_df,
        "pc_cols": pc_cols,
        "explained_ratio_selected": pca.explained_variance_ratio_,
        "explained_ratio_full": full_pca.explained_variance_ratio_,
        "cumulative_variance": float(np.sum(pca.explained_variance_ratio_)),
        "loadings_df": loadings,
    }
