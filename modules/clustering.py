"""Module D: Unsupervised Clustering (K-Means & Hierarchical Clustering)."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from utils.helpers import validate_feature_target_selection


def prepare_clustering_matrix(df: pd.DataFrame, features: List[str], standardize: bool = True) -> np.ndarray:
    """Impute and optionally standardize numeric features for distance-based clustering."""
    validate_feature_target_selection(df, features, target=None)
    non_num = [c for c in features if not pd.api.types.is_numeric_dtype(df[c])]
    if non_num:
        raise ValueError(f"Clustering requires numeric features. Non-numeric selected: {non_num}")
    if len(df) < 3:
        raise ValueError("Need at least 3 samples for clustering analysis.")

    X = SimpleImputer(strategy="median").fit_transform(df[features])
    if standardize:
        X = StandardScaler().fit_transform(X)
    return X


def compute_elbow_and_silhouette(X: np.ndarray, max_k: int = 10, random_state: int = 42) -> Dict[str, List[Any]]:
    """Evaluate K-Means inertia and silhouette scores across k = 2..max_k."""
    upper_k = min(max_k, len(X) - 1)
    if upper_k < 2:
        raise ValueError("Not enough samples to evaluate multiple clusters.")

    k_values = list(range(2, upper_k + 1))
    inertias: List[float] = []
    silhouettes: List[float] = []
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels = km.fit_predict(X)
        inertias.append(float(km.inertia_))
        silhouettes.append(float(silhouette_score(X, labels)))
    return {"k_values": k_values, "inertias": inertias, "silhouettes": silhouettes}


def run_clustering_experiment(
    df: pd.DataFrame,
    features: List[str],
    algorithm: str = "K-Means Clustering",
    n_clusters: int = 3,
    linkage_method: str = "ward",
    standardize: bool = True,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Run K-Means or Hierarchical Clustering and project to 2D for visualization."""
    X = prepare_clustering_matrix(df, features, standardize=standardize)
    if n_clusters < 2 or n_clusters >= len(X):
        raise ValueError(f"Number of clusters must be between 2 and {len(X) - 1}.")

    centroids_2d = None
    linkage_matrix = None

    if algorithm == "K-Means Clustering":
        model = KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state)
        labels = model.fit_predict(X)
        inertia = float(model.inertia_)
    elif algorithm == "Hierarchical Clustering":
        model = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage_method)
        labels = model.fit_predict(X)
        inertia = None
        linkage_matrix = linkage(X, method=linkage_method)
    else:
        raise ValueError(f"Unsupported clustering algorithm: {algorithm}")

    sil_score = float(silhouette_score(X, labels))
    ch_score = float(calinski_harabasz_score(X, labels))
    db_score = float(davies_bouldin_score(X, labels))

    if X.shape[1] >= 2:
        if X.shape[1] == 2:
            coords_2d = X
            x_label, y_label = features[0], features[1]
            if algorithm == "K-Means Clustering":
                centroids_2d = model.cluster_centers_
        else:
            pca = PCA(n_components=2, random_state=random_state)
            coords_2d = pca.fit_transform(X)
            x_label, y_label = "PC1", "PC2"
            if algorithm == "K-Means Clustering":
                centroids_2d = pca.transform(model.cluster_centers_)
    else:
        coords_2d = np.column_stack([X[:, 0], np.zeros(len(X))])
        x_label, y_label = features[0], "Zero Axis"

    clustered_df = df[features].copy()
    clustered_df["Cluster"] = labels
    profile_df = clustered_df.groupby("Cluster").mean(numeric_only=True).round(3)
    profile_df["Count"] = clustered_df["Cluster"].value_counts().sort_index()

    elbow_data = compute_elbow_and_silhouette(X, max_k=min(10, len(X) - 1), random_state=random_state)

    return {
        "algorithm": algorithm,
        "labels": labels,
        "coords_2d": coords_2d,
        "x_label": x_label,
        "y_label": y_label,
        "centroids_2d": centroids_2d,
        "linkage_matrix": linkage_matrix,
        "metrics": {
            "Silhouette Score": sil_score,
            "Calinski-Harabasz": ch_score,
            "Davies-Bouldin": db_score,
            "Inertia": inertia,
        },
        "profile_df": profile_df,
        "clustered_df": clustered_df,
        "elbow": elbow_data,
    }
