"""
ML Lab – Intelligent Prediction & Analysis System
Interactive end-to-end Machine Learning Capstone Dashboard built with Streamlit, Scikit-learn, and Plotly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from modules.clustering import run_clustering_experiment
from modules.concepts import ALGORITHM_CONCEPTS
from modules.evaluation import (
    compare_classification_models,
    compare_clustering_models,
    compare_regression_models,
)
from modules.logistic_regression import evaluate_at_threshold, train_binary_logistic_model
from modules.pca import run_pca_analysis
from modules.preprocessing import apply_dataset_cleaning
from modules.regression import run_regression_analysis
from modules.supervised import SUPERVISED_ALGORITHMS, run_supervised_experiment
from utils.helpers import (
    BUILTIN_DATASETS,
    detect_column_types,
    get_dataset_summary,
    infer_problem_type,
    load_builtin_dataset,
    load_uploaded_csv,
)
from utils.visualization import (
    ACCENT_COLORS,
    apply_dark_layout,
    plot_actual_vs_predicted,
    plot_clusters_2d,
    plot_confusion_matrix,
    plot_correlation_heatmap,
    plot_dendrogram_seaborn,
    plot_distribution,
    plot_elbow_curve,
    plot_pca_variance,
    plot_regression_line_1d,
    plot_residuals,
    plot_sigmoid_curve,
)

BASE_DIR = Path(__file__).resolve().parent
CSS_PATH = BASE_DIR / "assets" / "style.css"

PAGES = [
    "Home / Overview",
    "Dataset Explorer",
    "Data Preprocessing",
    "Supervised Learning",
    "Regression Analysis",
    "Logistic Regression",
    "Unsupervised Learning",
    "PCA Visualization",
    "Model Evaluation",
    "ML Concepts",
    "About the Project",
]


def configure_page() -> None:
    st.set_page_config(
        page_title="ML Lab – Intelligent Prediction & Analysis System",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    if CSS_PATH.exists():
        st.markdown(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def render_hero(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="ml-hero">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_cards(items: List[Dict[str, str]]) -> None:
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        sub_html = f'<div class="metric-sub">{item["sub"]}</div>' if item.get("sub") else ""
        col.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">{item["label"]}</div>
                <div class="metric-value">{item["value"]}</div>
                {sub_html}
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_concept_block(algo_name: str, expanded: bool = False) -> None:
    """Render standardized educational theory card for a given algorithm."""
    info = ALGORITHM_CONCEPTS.get(algo_name)
    if not info:
        return
    with st.expander(f"📘 Learn: {algo_name} — Theory, Math & Intuition", expanded=expanded):
        st.markdown(f'<span class="badge">{info["category"]}</span>', unsafe_allow_html=True)
        st.markdown(f"**Simple Definition:** {info['definition']}")
        st.markdown("**Mathematical Formulation:**")
        st.latex(info["formula"])

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**How It Works**")
            for step in info["how_it_works"]:
                st.markdown(f"- {step}")
            st.markdown("**Real-World Applications**")
            for app in info["real_world"]:
                st.markdown(f"- {app}")
        with col2:
            st.markdown("**Advantages**")
            for p in info["pros"]:
                st.markdown(f"- ✅ {p}")
            st.markdown("**Disadvantages**")
            for c in info["cons"]:
                st.markdown(f"- ⚠️ {c}")

        st.info(f"**When to Use:** {info['when_to_use']}\n\n**Example:** {info['example_note']}")


def init_dataset_sidebar() -> tuple[pd.DataFrame, str, Optional[str]]:
    """Manage global dataset selection (built-in or CSV upload) in sidebar."""
    st.sidebar.markdown("## 🧠 ML Lab")
    st.sidebar.caption("Intelligent Prediction & Analysis System")
    st.sidebar.markdown("---")

    page = st.sidebar.radio("Navigation", PAGES, label_visibility="collapsed")
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📂 Active Dataset")

    source_mode = st.sidebar.radio(
        "Dataset Source",
        ["Built-in Datasets", "Upload CSV"],
        horizontal=True,
        key="dataset_source_mode",
    )

    df: pd.DataFrame
    dataset_label: str
    default_target: Optional[str] = None

    if source_mode == "Built-in Datasets":
        choice = st.sidebar.selectbox("Select Sample Dataset", list(BUILTIN_DATASETS.keys()))
        df, meta = load_builtin_dataset(choice)
        dataset_label = choice
        default_target = meta.get("target")
    else:
        uploaded = st.sidebar.file_uploader("Upload a CSV file", type=["csv"])
        if uploaded is not None:
            try:
                df = load_uploaded_csv(uploaded)
                dataset_label = uploaded.name
                default_target = df.columns[-1]
            except ValueError as exc:
                st.sidebar.error(str(exc))
                df, meta = load_builtin_dataset("Iris (Classification)")
                dataset_label = "Iris (Fallback)"
                default_target = meta.get("target")
        else:
            st.sidebar.info("Upload a CSV above or switch to Built-in Datasets. Showing Iris by default.")
            df, meta = load_builtin_dataset("Iris (Classification)")
            dataset_label = "Iris (Default)"
            default_target = meta.get("target")

    # Allow optional use of preprocessed DataFrame generated in Module E
    if (
        "preprocessed_df" in st.session_state
        and st.session_state.get("preprocessed_source") == dataset_label
        and st.sidebar.checkbox("Use Preprocessed Dataset", value=False)
    ):
        df = st.session_state["preprocessed_df"]
        dataset_label = f"{dataset_label} [Preprocessed]"

    summary = get_dataset_summary(df)
    st.sidebar.caption(
        f"**Shape:** {summary['rows']} rows × {summary['cols']} cols  \n"
        f"**Numeric:** {len(summary['numeric_cols'])} | **Categorical:** {len(summary['categorical_cols'])}  \n"
        f"**Missing:** {summary['missing_cells']} | **Duplicates:** {summary['duplicate_rows']}"
    )
    return df, dataset_label, default_target, page


# ---------------------------------------------------------------------------
# Page Renderers
# ---------------------------------------------------------------------------

def page_home(df: pd.DataFrame, dataset_label: str) -> None:
    render_hero(
        "ML Lab – Intelligent Prediction & Analysis System",
        "An interactive end-to-end Machine Learning laboratory for data exploration, leakage-free preprocessing, "
        "supervised & unsupervised modeling, dimensionality reduction, and scientific model evaluation.",
    )
    summary = get_dataset_summary(df)
    render_metric_cards(
        [
            {"label": "Active Dataset", "value": dataset_label.split(" (")[0], "sub": f"{summary['memory_kb']} KB in memory"},
            {"label": "Total Records", "value": f"{summary['rows']:,}", "sub": f"{summary['duplicate_rows']} duplicate rows"},
            {"label": "Feature Count", "value": str(summary["cols"]), "sub": f"{len(summary['numeric_cols'])} num · {len(summary['categorical_cols'])} cat"},
            {"label": "Missing Values", "value": str(summary["missing_cells"]), "sub": "Ready for inspection"},
        ]
    )

    st.markdown('<div class="section-title">System Capabilities & Capstone Modules</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """
            <div class="concept-card">
                <h4>📊 Data & Preprocessing</h4>
                <p>Automatic column type detection, correlation heatmaps, missing-value imputation, duplicate removal,
                Label/One-Hot encoding, and Standardization/Normalization with before-and-after comparison.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="concept-card">
                <h4>🎯 Supervised Learning Lab</h4>
                <p>Train real Scikit-learn Pipelines for Linear Regression, Logistic Regression (with dynamic threshold & sigmoid curve),
                K-Nearest Neighbors, and Decision Trees with leakage-free train-test splits.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="concept-card">
                <h4>🧩 Unsupervised & Evaluation</h4>
                <p>Discover structure with K-Means, Hierarchical Dendrograms, Elbow Method, Silhouette Score,
                PCA variance projections, and task-isolated multi-model benchmarking.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-title">Quick Preview of Active Dataset</div>', unsafe_allow_html=True)
    st.dataframe(df.head(10), width="stretch")


def page_dataset_explorer(df: pd.DataFrame, dataset_label: str) -> None:
    render_hero("Dataset Explorer", f"Inspect schema, distributions, missingness, and feature correlations for {dataset_label}.")
    summary = get_dataset_summary(df)
    render_metric_cards(
        [
            {"label": "Rows", "value": str(summary["rows"])},
            {"label": "Columns", "value": str(summary["cols"])},
            {"label": "Numeric Columns", "value": str(len(summary["numeric_cols"]))},
            {"label": "Categorical Columns", "value": str(len(summary["categorical_cols"]))},
            {"label": "Missing Cells", "value": str(summary["missing_cells"])},
        ]
    )

    tab1, tab2, tab3, tab4 = st.tabs(["Preview & Schema", "Summary Statistics", "Distributions", "Correlation Heatmap"])
    with tab1:
        n_rows = st.slider("Preview rows", 5, min(100, len(df)), min(15, len(df)))
        st.dataframe(df.head(n_rows), width="stretch")

        schema_df = pd.DataFrame(
            {
                "Column": df.columns,
                "Dtype": [str(t) for t in df.dtypes],
                "Detected Type": ["Numeric" if c in summary["numeric_cols"] else "Categorical" for c in df.columns],
                "Missing Count": [int(df[c].isna().sum()) for c in df.columns],
                "Unique Values": [int(df[c].nunique(dropna=True)) for c in df.columns],
            }
        )
        st.markdown("#### Column Schema & Data Quality")
        st.dataframe(schema_df, width="stretch")

    with tab2:
        if summary["numeric_cols"]:
            st.markdown("#### Numeric Statistics")
            st.dataframe(df[summary["numeric_cols"]].describe().T.round(3), width="stretch")
        if summary["categorical_cols"]:
            st.markdown("#### Categorical Statistics")
            st.dataframe(df[summary["categorical_cols"]].astype(str).describe().T, width="stretch")

    with tab3:
        col_choice = st.selectbox("Select column to visualize", df.columns.tolist())
        hue_opts = ["None"] + summary["categorical_cols"]
        hue_choice = st.selectbox("Color / Group by (optional)", hue_opts)
        fig = plot_distribution(df, col_choice, None if hue_choice == "None" else hue_choice)
        st.plotly_chart(fig, width="stretch")

    with tab4:
        if len(summary["numeric_cols"]) >= 2:
            fig = plot_correlation_heatmap(df, summary["numeric_cols"])
            st.plotly_chart(fig, width="stretch")
        else:
            st.warning("At least 2 numeric columns are required to compute a correlation matrix.")


def page_preprocessing(df: pd.DataFrame, dataset_label: str, default_target: Optional[str]) -> None:
    render_hero(
        "Module E: Data Preprocessing",
        "Clean missing values, remove duplicates, encode categoricals, scale features, and inspect before-and-after transformations.",
    )
    render_concept_block("Data Preprocessing & Feature Scaling")

    c1, c2, c3 = st.columns(3)
    with c1:
        drop_dups = st.checkbox("Remove duplicate records", value=True)
        num_impute = st.selectbox("Numeric Missing Imputation", ["median", "mean", "most_frequent", "drop_rows", "none"])
        cat_impute = st.selectbox("Categorical Missing Imputation", ["most_frequent", "constant", "drop_rows", "none"])
    with c2:
        encoding_method = st.selectbox("Categorical Encoding", ["One-Hot Encoding", "Label Encoding", "None"])
        scaling_method = st.selectbox(
            "Feature Scaling / Normalization",
            ["Standardization (Z-Score)", "Min-Max Normalization [0, 1]", "L2 Row Normalization", "None"],
        )
    with c3:
        target_options = ["None (Transform All)"] + df.columns.tolist()
        default_idx = target_options.index(default_target) if default_target in target_options else 0
        preserve_target = st.selectbox("Preserve Target Column (untouched)", target_options, index=default_idx)
        test_ratio = st.slider("Preview Train-Test Split Ratio (Test %)", 0.1, 0.4, 0.2, 0.05)

    exclude_cols = [] if preserve_target == "None (Transform All)" else [preserve_target]

    if st.button("Apply Preprocessing & Compare", type="primary"):
        before_df, after_df, summary = apply_dataset_cleaning(
            df,
            drop_duplicates=drop_dups,
            num_impute=num_impute,
            cat_impute=cat_impute,
            encoding_method=encoding_method,
            scaling_method=scaling_method,
            exclude_cols=exclude_cols,
        )
        st.session_state["prep_result"] = (before_df, after_df, summary)
        st.session_state["preprocessed_df"] = after_df
        st.session_state["preprocessed_source"] = dataset_label.replace(" [Preprocessed]", "")

    if "prep_result" in st.session_state:
        before_df, after_df, summary = st.session_state["prep_result"]
        render_metric_cards(
            [
                {"label": "Rows (Before → After)", "value": f"{summary['rows_before']} → {summary['rows_after']}", "sub": f"{summary['duplicates_removed']} duplicates removed"},
                {"label": "Columns (Before → After)", "value": f"{summary['cols_before']} → {summary['cols_after']}", "sub": f"{summary['encoded_columns']} encoded cols"},
                {"label": "Missing (Before → After)", "value": f"{summary['missing_before']} → {summary['missing_after']}", "sub": f"{summary['scaled_columns']} scaled cols"},
                {"label": "Train / Test Split", "value": f"{int((1-test_ratio)*summary['rows_after'])} / {int(test_ratio*summary['rows_after'])}", "sub": f"{int((1-test_ratio)*100)}% / {int(test_ratio*100)}% split"},
            ]
        )

        col_b, col_a = st.columns(2)
        with col_b:
            st.markdown("#### Before Preprocessing")
            st.dataframe(before_df.head(12), width="stretch")
        with col_a:
            st.markdown("#### After Preprocessing")
            st.dataframe(after_df.head(12), width="stretch")

        num_before, _ = detect_column_types(before_df)
        common_num = [c for c in num_before if c in after_df.columns and c not in exclude_cols]
        if common_num:
            compare_col = st.selectbox("Compare Before vs After Feature Distribution", common_num)
            cb, ca = st.columns(2)
            with cb:
                st.plotly_chart(plot_distribution(before_df, compare_col), width="stretch", key="prep_b")
            with ca:
                st.plotly_chart(plot_distribution(after_df, compare_col), width="stretch", key="prep_a")

        st.success("Preprocessed dataset cached! Enable 'Use Preprocessed Dataset' in the sidebar to test downstream, or note that supervised modules also fit train-only Pipelines automatically to prevent data leakage.")


def render_live_prediction_widget(
    pipeline: Any,
    df: pd.DataFrame,
    features: List[str],
    is_classification: bool,
    key_prefix: str,
    class_names: Optional[List[str]] = None,
) -> None:
    """Allow interactive single-sample prediction using the trained pipeline."""
    with st.expander("🔮 Try a Live Prediction on Custom Input"):
        input_data: Dict[str, Any] = {}
        cols = st.columns(min(3, len(features)))
        for idx, feat in enumerate(features):
            c = cols[idx % len(cols)]
            if pd.api.types.is_numeric_dtype(df[feat]):
                min_v = float(df[feat].min())
                max_v = float(df[feat].max())
                med_v = float(df[feat].median())
                input_data[feat] = c.number_input(feat, value=med_v, min_value=min_v - abs(min_v), max_value=max_v * 2 + 1, key=f"{key_prefix}_{feat}")
            else:
                opts = df[feat].dropna().astype(str).unique().tolist()
                input_data[feat] = c.selectbox(feat, opts, key=f"{key_prefix}_{feat}")

        if st.button("Predict Custom Sample", key=f"{key_prefix}_btn"):
            sample_df = pd.DataFrame([input_data])
            pred = pipeline.predict(sample_df)[0]
            if is_classification:
                display_label = class_names[int(pred)] if class_names and int(pred) < len(class_names) else pred
                if hasattr(pipeline, "predict_proba"):
                    prob = float(np.max(pipeline.predict_proba(sample_df)[0]))
                    st.success(f"**Predicted Class:** `{display_label}` (Confidence: `{prob:.2%}`)")
                else:
                    st.success(f"**Predicted Class:** `{display_label}`")
            else:
                st.success(f"**Predicted Output Value:** `{pred:.4f}`")


def page_supervised(df: pd.DataFrame, default_target: Optional[str]) -> None:
    render_hero(
        "Module A: Supervised Learning",
        "Train Linear Regression, Logistic Regression, K-Nearest Neighbors, or Decision Tree Classifiers using leakage-free Pipelines.",
    )

    c1, c2 = st.columns([1.2, 2])
    with c1:
        algorithm = st.selectbox("Select Algorithm", SUPERVISED_ALGORITHMS)
        target_idx = df.columns.tolist().index(default_target) if default_target in df.columns else len(df.columns) - 1
        target = st.selectbox("Target Variable (y)", df.columns.tolist(), index=target_idx)
        inferred = infer_problem_type(df[target])
        st.caption(f"Detected Target Task: **{inferred}**")

        avail_features = [c for c in df.columns if c != target]
        features = st.multiselect("Input Features (X)", avail_features, default=avail_features)

        test_size = st.slider("Test Split Size", 0.1, 0.4, 0.2, 0.05)
        scale_features = st.checkbox("Standardize Numeric Features (inside train Pipeline)", value=True)
        knn_k = st.slider("KNN Neighbors (k)", 1, 25, 5) if "KNN" in algorithm else 5
        max_depth = st.slider("Decision Tree Max Depth", 1, 20, 5) if "Decision Tree" in algorithm else 5

        train_clicked = st.button("Train Supervised Model", type="primary", width="stretch")

    with c2:
        render_concept_block(algorithm, expanded=False)
        if train_clicked:
            try:
                res = run_supervised_experiment(
                    df,
                    features=features,
                    target=target,
                    algorithm=algorithm,
                    test_size=test_size,
                    scale_features=scale_features,
                    knn_k=knn_k,
                    max_depth=max_depth,
                )
                st.session_state["sup_result"] = res
            except ValueError as exc:
                st.error(str(exc))

        if "sup_result" in st.session_state:
            res = st.session_state["sup_result"]
            cards = [
                {"label": k, "value": f"{v:.4f}"} for k, v in res["metrics"].items()
            ]
            render_metric_cards(cards)
            st.caption(f"Trained on {res['train_rows']} rows · Evaluated on {res['test_rows']} unseen test rows.")

            if res["task"] == "Classification":
                fig = plot_confusion_matrix(res["confusion_matrix"], res["class_names"], title=f"{res['algorithm']} Confusion Matrix")
                st.plotly_chart(fig, width="stretch")
            else:
                fig = plot_actual_vs_predicted(res["y_test"], res["y_pred"], title=f"{res['algorithm']}: Actual vs Predicted")
                st.plotly_chart(fig, width="stretch")

            st.markdown("#### Actual vs Predicted Values (Test Set)")
            st.dataframe(res["predictions_df"].head(25), width="stretch")
            render_live_prediction_widget(
                res["pipeline"],
                df,
                features,
                res["task"] == "Classification",
                key_prefix="sup_live",
                class_names=res.get("class_names"),
            )


def page_regression(df: pd.DataFrame, default_target: Optional[str]) -> None:
    render_hero(
        "Module B: Regression Analysis",
        "Analyze Linear Regression with feature scaling, fitted coefficients, residual diagnostics, and MAE / MSE / RMSE / R².",
    )
    render_concept_block("Linear Regression")

    num_cols, _ = detect_column_types(df)
    if len(num_cols) < 2:
        st.error("Regression Analysis requires at least 2 numeric columns (1 feature + 1 numeric target). Please load Diabetes or upload a numeric CSV.")
        return

    c1, c2 = st.columns([1.1, 2])
    with c1:
        default_t = default_target if default_target in num_cols else num_cols[-1]
        target = st.selectbox("Dependent Variable (y)", num_cols, index=num_cols.index(default_t))
        avail_feats = [c for c in df.columns if c != target]
        default_feats = [c for c in num_cols if c != target][:1]
        features = st.multiselect("Independent Variable(s) (X)", avail_feats, default=default_feats)
        scaling = st.selectbox("Feature Scaling", ["StandardScaler", "MinMaxScaler", "None"])
        test_size = st.slider("Test Split Size", 0.1, 0.4, 0.2, 0.05, key="reg_split")
        run_btn = st.button("Fit Linear Regression", type="primary", width="stretch")

    with c2:
        if run_btn:
            try:
                st.session_state["reg_result"] = run_regression_analysis(
                    df, features=features, target=target, test_size=test_size, scaling=scaling
                )
            except ValueError as exc:
                st.error(str(exc))

        if "reg_result" in st.session_state:
            res = st.session_state["reg_result"]
            render_metric_cards([{"label": k, "value": f"{v:.4f}"} for k, v in res["metrics"].items()])

            if res["is_univariate"]:
                feat_name = features[0]
                fig_line = plot_regression_line_1d(
                    res["X_test"][feat_name].to_numpy(),
                    res["y_test"],
                    res["y_pred"],
                    x_label=feat_name,
                    y_label=target,
                )
                st.plotly_chart(fig_line, width="stretch")
            else:
                fig_avp = plot_actual_vs_predicted(res["y_test"], res["y_pred"], title="Multi-Feature Regression: Actual vs Predicted")
                st.plotly_chart(fig_avp, width="stretch")

            t1, t2, t3 = st.tabs(["Residual Diagnostics", "Model Coefficients", "Predictions Table"])
            with t1:
                st.plotly_chart(plot_residuals(res["y_test"], res["y_pred"]), width="stretch")
            with t2:
                st.write(f"**Intercept (b₀):** `{res['intercept']:.4f}`")
                st.dataframe(res["coef_df"], width="stretch")
            with t3:
                st.dataframe(res["predictions_df"].head(30), width="stretch")


def page_logistic(df: pd.DataFrame, default_target: Optional[str]) -> None:
    render_hero(
        "Module C: Logistic Regression",
        "Binary classification with predicted probabilities, interactive decision threshold tuning, confusion matrix, and sigmoid curve.",
    )
    render_concept_block("Logistic Regression")

    c1, c2 = st.columns([1.1, 2])
    with c1:
        cat_candidates = [c for c in df.columns if infer_problem_type(df[c]) == "Classification"]
        if not cat_candidates:
            st.error("No categorical or discrete classification target found in this dataset. Switch to Breast Cancer, Iris, or Customer Churn.")
            return
        def_idx = cat_candidates.index(default_target) if default_target in cat_candidates else 0
        target = st.selectbox("Classification Target", cat_candidates, index=def_idx)
        classes = sorted(df[target].dropna().astype(str).unique().tolist())
        pos_class = st.selectbox("Positive Class (y = 1)", classes, index=0)
        if len(classes) > 2:
            st.info(f"Multiclass column detected ({len(classes)} classes). Using One-vs-Rest: '{pos_class}' vs Rest.")

        avail_feats = [c for c in df.columns if c != target]
        features = st.multiselect("Input Features", avail_feats, default=avail_feats)
        c_reg = st.slider("Regularization Strength (C)", 0.05, 10.0, 1.0, 0.05)
        test_size = st.slider("Test Split Size", 0.1, 0.4, 0.2, 0.05, key="log_split")
        train_btn = st.button("Train Logistic Classifier", type="primary", width="stretch")

    with c2:
        if train_btn:
            try:
                st.session_state["log_bundle"] = train_binary_logistic_model(
                    df, features=features, target=target, positive_class=pos_class, test_size=test_size, c_reg=c_reg
                )
            except ValueError as exc:
                st.error(str(exc))

        if "log_bundle" in st.session_state:
            bundle = st.session_state["log_bundle"]
            threshold = st.slider(
                "Classification Decision Threshold",
                min_value=0.05,
                max_value=0.95,
                value=0.50,
                step=0.05,
                help="Adjusting the threshold updates Precision, Recall, F1, and Confusion Matrix in real time.",
            )
            eval_res = evaluate_at_threshold(bundle, threshold=threshold)
            cards = [
                {"label": k, "value": f"{v:.4f}" if not np.isnan(v) else "N/A"}
                for k, v in eval_res["metrics"].items()
            ]
            render_metric_cards(cards)

            ch1, ch2 = st.columns(2)
            with ch1:
                st.plotly_chart(
                    plot_confusion_matrix(eval_res["confusion_matrix"], eval_res["class_names"]),
                    width="stretch",
                )
            with ch2:
                st.plotly_chart(
                    plot_sigmoid_curve(threshold=threshold, z_samples=bundle["z_scores"], y_probs=bundle["y_prob"]),
                    width="stretch",
                )

            st.markdown("#### Predicted Probabilities (Test Set)")
            st.dataframe(eval_res["prob_df"].head(25), width="stretch")


def page_clustering(df: pd.DataFrame) -> None:
    render_hero(
        "Module D: Unsupervised Learning",
        "Discover latent clusters using K-Means and Hierarchical Clustering with Elbow Method, Dendrograms, and Silhouette Score.",
    )

    num_cols, _ = detect_column_types(df)
    if len(num_cols) < 2:
        st.error("Unsupervised Clustering requires at least 2 numeric features.")
        return

    c1, c2 = st.columns([1.1, 2])
    with c1:
        algo = st.selectbox("Clustering Algorithm", ["K-Means Clustering", "Hierarchical Clustering"])
        features = st.multiselect("Numeric Features", num_cols, default=num_cols[: min(4, len(num_cols))])
        n_clusters = st.slider("Number of Clusters (k)", 2, min(10, max(3, len(df) - 1)), 3)
        linkage_method = (
            st.selectbox("Linkage Criterion", ["ward", "complete", "average", "single"])
            if algo == "Hierarchical Clustering"
            else "ward"
        )
        standardize = st.checkbox("Standardize Features (Recommended)", value=True)
        run_btn = st.button("Run Clustering", type="primary", width="stretch")

    with c2:
        render_concept_block(algo)
        if run_btn:
            try:
                st.session_state["clust_res"] = run_clustering_experiment(
                    df,
                    features=features,
                    algorithm=algo,
                    n_clusters=n_clusters,
                    linkage_method=linkage_method,
                    standardize=standardize,
                )
            except ValueError as exc:
                st.error(str(exc))

        if "clust_res" in st.session_state:
            res = st.session_state["clust_res"]
            m = res["metrics"]
            cards = [
                {"label": "Silhouette Score", "value": f"{m['Silhouette Score']:.4f}", "sub": "Higher is better (-1 to +1)"},
                {"label": "Calinski-Harabasz", "value": f"{m['Calinski-Harabasz']:.2f}", "sub": "Cluster separation"},
                {"label": "Davies-Bouldin", "value": f"{m['Davies-Bouldin']:.4f}", "sub": "Lower is better"},
            ]
            if m["Inertia"] is not None:
                cards.append({"label": "K-Means Inertia", "value": f"{m['Inertia']:.2f}", "sub": "Within-cluster SSE"})
            render_metric_cards(cards)

            fig_c = plot_clusters_2d(
                res["coords_2d"],
                res["labels"],
                res["x_label"],
                res["y_label"],
                title=f"{res['algorithm']} (k = {n_clusters})",
                centroids_2d=res["centroids_2d"],
            )
            st.plotly_chart(fig_c, width="stretch")

            t1, t2 = st.tabs(["Elbow & Silhouette Analysis", "Cluster Profiles" if res["linkage_matrix"] is None else "Dendrogram & Profiles"])
            with t1:
                elbow = res["elbow"]
                st.plotly_chart(
                    plot_elbow_curve(elbow["k_values"], elbow["inertias"], elbow["silhouettes"]),
                    width="stretch",
                )
            with t2:
                if res["linkage_matrix"] is not None:
                    fig_den = plot_dendrogram_seaborn(res["linkage_matrix"])
                    st.pyplot(fig_den, width="stretch")
                st.markdown("#### Mean Feature Values per Cluster")
                st.dataframe(res["profile_df"], width="stretch")


def page_pca(df: pd.DataFrame, default_target: Optional[str]) -> None:
    render_hero(
        "PCA Visualization",
        "Reduce high-dimensional numeric data into orthogonal Principal Components and inspect explained variance ratios.",
    )
    render_concept_block("Principal Component Analysis (PCA)")

    num_cols, cat_cols = detect_column_types(df)
    if len(num_cols) < 2:
        st.error("PCA requires at least 2 numeric features.")
        return

    c1, c2 = st.columns([1.1, 2])
    with c1:
        features = st.multiselect("Numeric Features for PCA", num_cols, default=num_cols)
        max_comp = max(2, min(len(features), 10))
        n_comp = st.slider("Number of Principal Components", 2, max_comp, min(3, max_comp))
        standardize = st.checkbox("Standardize before PCA (Recommended)", value=True)
        color_options = ["None"] + [c for c in df.columns if c not in features]
        def_c_idx = color_options.index(default_target) if default_target in color_options else 0
        color_col = st.selectbox("Color Projection By (optional)", color_options, index=def_c_idx)
        run_btn = st.button("Compute PCA Projection", type="primary", width="stretch")

    with c2:
        if run_btn:
            try:
                st.session_state["pca_res"] = run_pca_analysis(
                    df,
                    features=features,
                    n_components=n_comp,
                    standardize=standardize,
                    color_col=None if color_col == "None" else color_col,
                )
            except ValueError as exc:
                st.error(str(exc))

        if "pca_res" in st.session_state:
            res = st.session_state["pca_res"]
            exp = res["explained_ratio_selected"]
            render_metric_cards(
                [
                    {"label": "PC1 Variance", "value": f"{exp[0]*100:.2f}%"},
                    {"label": "PC2 Variance", "value": f"{exp[1]*100:.2f}%"},
                    {"label": f"Cumulative ({len(exp)} PCs)", "value": f"{res['cumulative_variance']*100:.2f}%"},
                ]
            )

            pc_df = res["pc_df"]
            hue = color_col if (color_col != "None" and color_col in pc_df.columns) else None
            fig_2d = px.scatter(
                pc_df,
                x="PC1",
                y="PC2",
                color=hue,
                color_discrete_sequence=ACCENT_COLORS,
                opacity=0.85,
            )
            st.plotly_chart(apply_dark_layout(fig_2d, "2D PCA Projection (PC1 vs PC2)"), width="stretch")

            if len(res["pc_cols"]) >= 3:
                fig_3d = px.scatter_3d(
                    pc_df,
                    x="PC1",
                    y="PC2",
                    z="PC3",
                    color=hue,
                    color_discrete_sequence=ACCENT_COLORS,
                    opacity=0.85,
                )
                st.plotly_chart(apply_dark_layout(fig_3d, "3D PCA Projection (PC1 vs PC2 vs PC3)", height=500), width="stretch")

            st.plotly_chart(plot_pca_variance(res["explained_ratio_full"]), width="stretch")
            st.markdown("#### Feature Loadings (Component Weights)")
            st.dataframe(res["loadings_df"], width="stretch")


def page_evaluation(df: pd.DataFrame, default_target: Optional[str]) -> None:
    render_hero(
        "Model Evaluation & Comparison",
        "Benchmark multiple algorithms fairly on the exact same split using strictly task-appropriate metrics.",
    )
    st.info(
        "**Metric Isolation Guarantee:** Classification, Regression, and Clustering models are evaluated on separate "
        "tasks with their own valid metrics—never mixed on the same scale."
    )

    task_type = st.radio("Select Evaluation Task", ["Classification", "Regression", "Clustering"], horizontal=True)
    num_cols, _ = detect_column_types(df)

    if task_type in ("Classification", "Regression"):
        if task_type == "Classification":
            valid_targets = [c for c in df.columns if infer_problem_type(df[c]) == "Classification"]
        else:
            valid_targets = num_cols

        if not valid_targets:
            st.warning(f"No suitable target columns detected for {task_type} in the current dataset.")
            return

        def_idx = valid_targets.index(default_target) if default_target in valid_targets else 0
        c1, c2, c3 = st.columns(3)
        with c1:
            target = st.selectbox("Target Variable", valid_targets, index=def_idx)
        with c2:
            test_size = st.slider("Test Split Size", 0.1, 0.4, 0.2, 0.05, key="eval_split")
        with c3:
            knn_k = st.slider("KNN k", 1, 20, 5, key="eval_k")
            max_depth = st.slider("Decision Tree Max Depth", 1, 15, 5, key="eval_d")

        avail_feats = [c for c in df.columns if c != target]
        features = st.multiselect("Input Features", avail_feats, default=avail_feats, key="eval_feats")

        if st.button(f"Run {task_type} Benchmark", type="primary"):
            try:
                if task_type == "Classification":
                    st.session_state["eval_res"] = compare_classification_models(
                        df, features, target, test_size=test_size, knn_k=knn_k, max_depth=max_depth
                    )
                else:
                    st.session_state["eval_res"] = compare_regression_models(
                        df, features, target, test_size=test_size, knn_k=knn_k, max_depth=max_depth
                    )
            except ValueError as exc:
                st.error(str(exc))
    else:
        if len(num_cols) < 2:
            st.warning("Need at least 2 numeric features for Clustering comparison.")
            return
        c1, c2 = st.columns(2)
        with c1:
            features = st.multiselect("Numeric Features", num_cols, default=num_cols, key="eval_c_feats")
        with c2:
            n_clusters = st.slider("Number of Clusters (k)", 2, min(10, len(df) - 1), 3, key="eval_k_clust")

        if st.button("Run Clustering Benchmark", type="primary"):
            try:
                st.session_state["eval_res"] = compare_clustering_models(df, features, n_clusters=n_clusters)
            except ValueError as exc:
                st.error(str(exc))

    if "eval_res" in st.session_state and st.session_state["eval_res"]["task"] == task_type:
        res = st.session_state["eval_res"]
        res_df = res["results_df"]
        st.success(f"Top Performing Model for **{task_type}**: `{res['best_model']}`")
        st.dataframe(res_df, width="stretch")

        metric_cols = [c for c in res_df.columns if c != "Model"]
        selected_metric = st.selectbox("Chart Metric", metric_cols)
        fig = px.bar(
            res_df,
            x="Model",
            y=selected_metric,
            color="Model",
            text_auto=True,
            color_discrete_sequence=ACCENT_COLORS,
        )
        st.plotly_chart(apply_dark_layout(fig, f"{task_type} Comparison — {selected_metric}"), width="stretch")


def page_ml_concepts() -> None:
    render_hero(
        "ML Concepts — Algorithm Encyclopedia",
        "Complete theoretical reference covering definitions, intuition, mathematical formulas, real-world use cases, and trade-offs.",
    )
    algo_names = list(ALGORITHM_CONCEPTS.keys())
    selected = st.selectbox("Jump to Topic", ["All Algorithms"] + algo_names)
    items = algo_names if selected == "All Algorithms" else [selected]
    for name in items:
        render_concept_block(name, expanded=(selected != "All Algorithms" or name == algo_names[0]))


def page_about() -> None:
    render_hero(
        "About the Project & Academic Viva Guide",
        "Architecture overview, leakage-prevention methodology, and structured talking points for project demonstration.",
    )
    st.markdown(
        """
        ### 1. Project Architecture
        `ML Lab` separates **UI presentation** (`app.py`), **visualization helpers** (`utils/visualization.py`),
        **data validation** (`utils/helpers.py`), and **independent ML engines** (`modules/*.py`):
        - `modules/preprocessing.py`: Imputation, duplicate removal, Label/One-Hot encoding, and `ColumnTransformer` pipelines.
        - `modules/supervised.py`: Unified pipeline runner for Linear Regression, Logistic Regression, KNN, and Decision Trees.
        - `modules/regression.py`: Dedicated OLS Regression with residual diagnostics and coefficient tables.
        - `modules/logistic_regression.py`: Binary Logistic Regression with sigmoid curves and real-time threshold sweeping.
        - `modules/clustering.py`: K-Means, Hierarchical Agglomerative Clustering, Elbow Method, Dendrograms, and Silhouette Score.
        - `modules/pca.py`: Standardized PCA projection, loadings, and cumulative explained variance.
        - `modules/evaluation.py`: Task-isolated model benchmarking across Classification, Regression, and Clustering.

        ### 2. Data Leakage Prevention
        Every supervised model wraps imputation, encoding, and scaling inside a Scikit-learn `Pipeline` fitted **only** on `X_train`.
        The test set (`X_test`) is transformed using training statistics, ensuring evaluation metrics reflect true generalization.

        ### 3. Academic Viva Demonstration Flow (5-Minute Walkthrough)
        1. **Start on Home & Dataset Explorer:** Load `Customer Churn Sample` or `Iris` to demonstrate automatic numeric/categorical detection and correlation heatmaps.
        2. **Show Module E (Preprocessing):** Clean missing values and duplicates, show before-and-after distributions, and explain why scaling happens inside train pipelines.
        3. **Show Module B & C (Regression & Logistic):** Fit Linear Regression on `Diabetes` (explain R² & RMSE), then switch to `Breast Cancer` in Logistic Regression and slide the threshold from `0.50` to `0.30` to demonstrate Precision–Recall trade-offs live.
        4. **Show Module D & PCA:** Run K-Means on `Iris`, point to the Elbow bend at `k = 3` and Silhouette Score, then open `PCA Visualization` to show 2D class separability and explained variance.
        5. **Finish on Model Evaluation:** Benchmark Classification or Regression models side by side and explain why metrics are isolated by task type.
        """
    )


def main() -> None:
    configure_page()
    df, dataset_label, default_target, page = init_dataset_sidebar()

    if page == "Home / Overview":
        page_home(df, dataset_label)
    elif page == "Dataset Explorer":
        page_dataset_explorer(df, dataset_label)
    elif page == "Data Preprocessing":
        page_preprocessing(df, dataset_label, default_target)
    elif page == "Supervised Learning":
        page_supervised(df, default_target)
    elif page == "Regression Analysis":
        page_regression(df, default_target)
    elif page == "Logistic Regression":
        page_logistic(df, default_target)
    elif page == "Unsupervised Learning":
        page_clustering(df)
    elif page == "PCA Visualization":
        page_pca(df, default_target)
    elif page == "Model Evaluation":
        page_evaluation(df, default_target)
    elif page == "ML Concepts":
        page_ml_concepts()
    elif page == "About the Project":
        page_about()


if __name__ == "__main__":
    main()
