"""Interactive Plotly and Matplotlib/Seaborn visualization helpers for ML Lab."""

from __future__ import annotations

from typing import List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns

DARK_TEMPLATE = "plotly_dark"
ACCENT_COLORS = ["#38BDF8", "#818CF8", "#34D399", "#F472B6", "#FBBF24", "#A78BFA"]


def apply_dark_layout(fig: go.Figure, title: str = "", height: int = 440) -> go.Figure:
    """Apply consistent dark theme styling to Plotly figures."""
    fig.update_layout(
        template=DARK_TEMPLATE,
        title=dict(text=title, font=dict(size=16, color="#F8FAFC")),
        paper_bgcolor="#0B1120",
        plot_bgcolor="#111827",
        font=dict(color="#CBD5E1", family="Inter, sans-serif"),
        height=height,
        margin=dict(l=45, r=25, t=55, b=45),
        legend=dict(bgcolor="rgba(17, 24, 39, 0.75)", bordercolor="#1E293B", borderwidth=1),
    )
    fig.update_xaxes(gridcolor="#1E293B", zerolinecolor="#334155")
    fig.update_yaxes(gridcolor="#1E293B", zerolinecolor="#334155")
    return fig


def plot_correlation_heatmap(df: pd.DataFrame, numeric_cols: List[str]) -> go.Figure:
    """Create an interactive correlation heatmap for numeric columns."""
    corr = df[numeric_cols].corr()
    fig = px.imshow(
        corr,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
    )
    return apply_dark_layout(fig, "Feature Correlation Matrix", height=480)


def plot_distribution(df: pd.DataFrame, col: str, color_col: Optional[str] = None) -> go.Figure:
    """Plot histogram + marginal box plot for numeric column or bar chart for categorical."""
    if pd.api.types.is_numeric_dtype(df[col]):
        fig = px.histogram(
            df,
            x=col,
            color=color_col if color_col and color_col != col else None,
            marginal="box",
            nbins=30,
            color_discrete_sequence=ACCENT_COLORS,
        )
        return apply_dark_layout(fig, f"Distribution of {col}")
    counts = df[col].astype(str).value_counts().reset_index()
    counts.columns = [col, "Count"]
    fig = px.bar(counts, x=col, y="Count", color=col, color_discrete_sequence=ACCENT_COLORS)
    return apply_dark_layout(fig, f"Category Counts: {col}")


def plot_actual_vs_predicted(y_true: np.ndarray, y_pred: np.ndarray, title: str = "Actual vs Predicted") -> go.Figure:
    """Scatterplot of actual vs predicted continuous targets with y = x reference line."""
    min_val = float(min(np.min(y_true), np.min(y_pred)))
    max_val = float(max(np.max(y_true), np.max(y_pred)))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=y_true,
            y=y_pred,
            mode="markers",
            name="Test Samples",
            marker=dict(color="#38BDF8", size=8, opacity=0.8, line=dict(width=1, color="#0F172A")),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode="lines",
            name="Ideal Fit (y = x)",
            line=dict(color="#34D399", dash="dash", width=2),
        )
    )
    fig.update_xaxes(title_text="Actual Values")
    fig.update_yaxes(title_text="Predicted Values")
    return apply_dark_layout(fig, title)


def plot_regression_line_1d(
    x_test: np.ndarray,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    x_label: str,
    y_label: str,
) -> go.Figure:
    """Plot scatterplot and fitted regression line for single-feature regression."""
    order = np.argsort(x_test)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x_test,
            y=y_test,
            mode="markers",
            name="Actual (Test)",
            marker=dict(color="#38BDF8", size=8, opacity=0.8),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_test[order],
            y=y_pred[order],
            mode="lines",
            name="Fitted Regression Line",
            line=dict(color="#F472B6", width=3),
        )
    )
    fig.update_xaxes(title_text=x_label)
    fig.update_yaxes(title_text=y_label)
    return apply_dark_layout(fig, f"Linear Regression: {y_label} vs {x_label}")


def plot_residuals(y_true: np.ndarray, y_pred: np.ndarray) -> go.Figure:
    """Plot residual errors against predicted values."""
    residuals = y_true - y_pred
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=y_pred,
            y=residuals,
            mode="markers",
            name="Residuals",
            marker=dict(color="#818CF8", size=8, opacity=0.8),
        )
    )
    fig.add_hline(y=0, line_dash="dash", line_color="#34D399")
    fig.update_xaxes(title_text="Predicted Values")
    fig.update_yaxes(title_text="Residual (Actual - Predicted)")
    return apply_dark_layout(fig, "Residuals vs Predicted Values")


def plot_confusion_matrix(cm: np.ndarray, class_names: Sequence[str], title: str = "Confusion Matrix") -> go.Figure:
    """Plot an annotated confusion matrix heatmap."""
    labels = [str(c) for c in class_names]
    fig = px.imshow(
        cm,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale="Blues",
        aspect="auto",
    )
    fig.update_xaxes(title_text="Predicted Label")
    fig.update_yaxes(title_text="True Label")
    return apply_dark_layout(fig, title, height=400)


def plot_sigmoid_curve(threshold: float = 0.5, z_samples: Optional[np.ndarray] = None, y_probs: Optional[np.ndarray] = None) -> go.Figure:
    """Plot the logistic sigmoid curve with configurable decision threshold and optional sample points."""
    z = np.linspace(-8, 8, 300)
    sig = 1.0 / (1.0 + np.exp(-z))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=z,
            y=sig,
            mode="lines",
            name="Sigmoid σ(z) = 1 / (1 + e⁻ᶻ)",
            line=dict(color="#38BDF8", width=3),
        )
    )
    fig.add_hline(
        y=threshold,
        line_dash="dash",
        line_color="#F472B6",
        annotation_text=f"Threshold = {threshold:.2f}",
        annotation_position="top left",
    )
    if z_samples is not None and y_probs is not None:
        clipped_z = np.clip(z_samples, -8, 8)
        fig.add_trace(
            go.Scatter(
                x=clipped_z,
                y=y_probs,
                mode="markers",
                name="Test Predictions",
                marker=dict(
                    color=["#34D399" if p >= threshold else "#FBBF24" for p in y_probs],
                    size=7,
                    opacity=0.8,
                ),
            )
        )
    fig.update_xaxes(title_text="Linear Combination z = wᵀx + b")
    fig.update_yaxes(title_text="Predicted Probability P(y=1|x)", range=[-0.05, 1.05])
    return apply_dark_layout(fig, "Logistic Sigmoid Function & Decision Threshold", height=420)


def plot_clusters_2d(
    coords_2d: np.ndarray,
    labels: Sequence[int],
    x_label: str,
    y_label: str,
    title: str,
    centroids_2d: Optional[np.ndarray] = None,
) -> go.Figure:
    """Plot 2D cluster scatterplot with optional cluster centroids."""
    df_plot = pd.DataFrame({x_label: coords_2d[:, 0], y_label: coords_2d[:, 1], "Cluster": [f"Cluster {l}" for l in labels]})
    fig = px.scatter(
        df_plot,
        x=x_label,
        y=y_label,
        color="Cluster",
        color_discrete_sequence=ACCENT_COLORS,
    )
    fig.update_traces(marker=dict(size=8, opacity=0.85))
    if centroids_2d is not None:
        fig.add_trace(
            go.Scatter(
                x=centroids_2d[:, 0],
                y=centroids_2d[:, 1],
                mode="markers",
                name="Centroids",
                marker=dict(symbol="x", size=14, color="#FFFFFF", line=dict(width=2, color="#F472B6")),
            )
        )
    return apply_dark_layout(fig, title)


def plot_elbow_curve(k_values: List[int], inertias: List[float], silhouettes: List[float]) -> go.Figure:
    """Plot Elbow Method (Inertia) and Silhouette Score side by side on dual y-axes."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=k_values,
            y=inertias,
            mode="lines+markers",
            name="Inertia (WCSS)",
            line=dict(color="#38BDF8", width=3),
            marker=dict(size=8),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=k_values,
            y=silhouettes,
            mode="lines+markers",
            name="Silhouette Score",
            yaxis="y2",
            line=dict(color="#34D399", width=3, dash="dot"),
            marker=dict(size=8),
        )
    )
    fig.update_layout(
        yaxis=dict(title="Inertia (Within-Cluster Sum of Squares)"),
        yaxis2=dict(title="Silhouette Score", overlaying="y", side="right", range=[-0.1, 1.0]),
    )
    fig.update_xaxes(title_text="Number of Clusters (k)", dtick=1)
    return apply_dark_layout(fig, "Elbow Method & Silhouette Score by k", height=420)


def plot_pca_variance(explained_ratio: np.ndarray) -> go.Figure:
    """Plot individual and cumulative explained variance ratio for PCA components."""
    n_comp = len(explained_ratio)
    components = [f"PC{i + 1}" for i in range(n_comp)]
    cumulative = np.cumsum(explained_ratio)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=components,
            y=explained_ratio * 100,
            name="Individual Variance (%)",
            marker_color="#38BDF8",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=components,
            y=cumulative * 100,
            mode="lines+markers",
            name="Cumulative Variance (%)",
            line=dict(color="#34D399", width=3),
            marker=dict(size=8),
        )
    )
    fig.update_xaxes(title_text="Principal Component")
    fig.update_yaxes(title_text="Explained Variance (%)", range=[0, 105])
    return apply_dark_layout(fig, "PCA Explained Variance Ratio", height=420)


def plot_dendrogram_seaborn(linkage_matrix: np.ndarray, max_d: Optional[float] = None) -> plt.Figure:
    """Render a clean dark-themed dendrogram using SciPy/Matplotlib for hierarchical clustering."""
    from scipy.cluster.hierarchy import dendrogram

    sns.set_style("dark")
    fig, ax = plt.subplots(figsize=(9, 4.2), facecolor="#0B1120")
    ax.set_facecolor("#111827")
    dendrogram(
        linkage_matrix,
        truncate_mode="lastp",
        p=24,
        leaf_rotation=45.0,
        leaf_font_size=9.0,
        show_contracted=True,
        ax=ax,
        color_threshold=max_d if max_d else 0.7 * max(linkage_matrix[:, 2]),
    )
    ax.set_title("Hierarchical Clustering Dendrogram (Truncated to 24 Leaves)", color="#F8FAFC", fontsize=12)
    ax.set_xlabel("Cluster / Sample Index (size)", color="#CBD5E1")
    ax.set_ylabel("Linkage Distance", color="#CBD5E1")
    ax.tick_params(colors="#94A3B8")
    for spine in ax.spines.values():
        spine.set_color("#1E293B")
    fig.tight_layout()
    return fig
