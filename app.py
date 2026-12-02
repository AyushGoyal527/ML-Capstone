"""
ML Lab – Intelligent Prediction & Analysis System (Vercel-Ready FastAPI Entrypoint)
Exports top-level `app = FastAPI(...)` for zero-config Vercel Python deployment.
"""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from scipy.cluster.hierarchy import dendrogram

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
    get_dataset_summary,
    infer_problem_type,
    load_builtin_dataset,
)

BASE_DIR = Path(__file__).resolve().parent
TEMPLATE_PATH = BASE_DIR / "templates" / "index.html"

app = FastAPI(
    title="ML Lab – Intelligent Prediction & Analysis System",
    version="2.0.0",
)


# ---------------------------------------------------------------------------
# Helpers & Request Schemas
# ---------------------------------------------------------------------------

def _json_safe_value(val: Any) -> Any:
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return None
    if isinstance(val, (np.floating,)):
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.bool_,)):
        return bool(val)
    if pd.isna(val):
        return None
    return val


def df_to_records(df: pd.DataFrame, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    sub = df.head(limit) if limit is not None else df
    return [
        {str(k): _json_safe_value(v) for k, v in row.items()}
        for row in sub.to_dict(orient="records")
    ]


def resolve_dataset(dataset_name: str, csv_text: Optional[str] = None) -> tuple[pd.DataFrame, Optional[str]]:
    if csv_text:
        try:
            df = pd.read_csv(io.StringIO(csv_text))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid CSV content: {exc}") from exc
        if df.empty or df.shape[1] < 2:
            raise HTTPException(status_code=400, detail="CSV must have at least 1 row and 2 columns.")
        return df, df.columns[-1]

    if dataset_name not in BUILTIN_DATASETS:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_name}' not found.")
    df, meta = load_builtin_dataset(dataset_name)
    return df, meta.get("target")


class DatasetRequest(BaseModel):
    dataset_name: str = "Iris (Classification)"
    csv_text: Optional[str] = None


class DistributionRequest(DatasetRequest):
    column: str
    hue: Optional[str] = None


class PreprocessRequest(DatasetRequest):
    drop_duplicates: bool = True
    num_impute: str = "median"
    cat_impute: str = "most_frequent"
    encoding_method: str = "One-Hot Encoding"
    scaling_method: str = "Standardization (Z-Score)"
    exclude_cols: List[str] = Field(default_factory=list)


class SupervisedRequest(DatasetRequest):
    features: List[str]
    target: str
    algorithm: str = "Logistic Regression"
    test_size: float = 0.2
    scale_features: bool = True
    knn_k: int = 5
    max_depth: int = 5
    custom_sample: Optional[Dict[str, Any]] = None


class RegressionRequest(DatasetRequest):
    features: List[str]
    target: str
    test_size: float = 0.2
    scaling: str = "StandardScaler"


class LogisticRequest(DatasetRequest):
    features: List[str]
    target: str
    positive_class: Optional[str] = None
    test_size: float = 0.2
    c_reg: float = 1.0
    threshold: float = 0.5


class ClusteringRequest(DatasetRequest):
    features: List[str]
    algorithm: str = "K-Means Clustering"
    n_clusters: int = 3
    linkage_method: str = "ward"
    standardize: bool = True


class PCARequest(DatasetRequest):
    features: List[str]
    n_components: int = 3
    standardize: bool = True
    color_col: Optional[str] = None


class EvaluateRequest(DatasetRequest):
    task_type: str = "Classification"
    features: List[str]
    target: Optional[str] = None
    test_size: float = 0.2
    knn_k: int = 5
    max_depth: int = 5
    n_clusters: int = 3


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
def serve_dashboard() -> HTMLResponse:
    if not TEMPLATE_PATH.exists():
        return HTMLResponse("<h1>ML Lab</h1><p>Frontend template not found.</p>", status_code=500)
    return HTMLResponse(TEMPLATE_PATH.read_text(encoding="utf-8"))


@app.get("/api/health")
def health_check() -> Dict[str, str]:
    return {"status": "ok", "app": "ML Lab"}


@app.get("/api/bootstrap")
def bootstrap_metadata() -> Dict[str, Any]:
    return {
        "datasets": BUILTIN_DATASETS,
        "supervised_algorithms": SUPERVISED_ALGORITHMS,
        "concepts": ALGORITHM_CONCEPTS,
    }


@app.post("/api/dataset/inspect")
def inspect_dataset(req: DatasetRequest) -> Dict[str, Any]:
    df, default_target = resolve_dataset(req.dataset_name, req.csv_text)
    summary = get_dataset_summary(df)

    schema = [
        {
            "column": str(col),
            "dtype": str(df[col].dtype),
            "detected_type": "Numeric" if col in summary["numeric_cols"] else "Categorical",
            "missing": int(df[col].isna().sum()),
            "unique": int(df[col].nunique(dropna=True)),
            "inferred_task": infer_problem_type(df[col]),
        }
        for col in df.columns
    ]

    num_stats = []
    if summary["numeric_cols"]:
        desc = df[summary["numeric_cols"]].describe().T.round(3).reset_index()
        desc = desc.rename(columns={"index": "feature"})
        num_stats = df_to_records(desc)

    cat_stats = []
    if summary["categorical_cols"]:
        desc_c = df[summary["categorical_cols"]].astype(str).describe().T.reset_index()
        desc_c = desc_c.rename(columns={"index": "feature"})
        cat_stats = df_to_records(desc_c)

    corr_matrix = None
    if len(summary["numeric_cols"]) >= 2:
        corr = df[summary["numeric_cols"]].corr().round(3)
        corr_matrix = {
            "labels": corr.columns.tolist(),
            "z": [[_json_safe_value(v) for v in row] for row in corr.to_numpy()],
        }

    # Include unique options per column for custom prediction inputs & class selectors
    col_options: Dict[str, Any] = {}
    for col in df.columns:
        if col in summary["numeric_cols"]:
            col_options[col] = {
                "type": "numeric",
                "median": _json_safe_value(df[col].median()),
                "unique_count": int(df[col].nunique(dropna=True)),
                "classes": [str(v) for v in sorted(df[col].dropna().unique()[:20])],
            }
        else:
            col_options[col] = {
                "type": "categorical",
                "classes": [str(v) for v in sorted(df[col].dropna().astype(str).unique()[:30])],
            }

    return {
        "summary": summary,
        "default_target": default_target,
        "columns": df.columns.tolist(),
        "schema": schema,
        "numeric_stats": num_stats,
        "categorical_stats": cat_stats,
        "correlation": corr_matrix,
        "preview": df_to_records(df, limit=50),
        "col_options": col_options,
    }


@app.post("/api/dataset/distribution")
def dataset_distribution(req: DistributionRequest) -> Dict[str, Any]:
    df, _ = resolve_dataset(req.dataset_name, req.csv_text)
    if req.column not in df.columns:
        raise HTTPException(status_code=400, detail=f"Column '{req.column}' not found.")

    is_num = bool(pd.api.types.is_numeric_dtype(df[req.column]))
    if is_num:
        if req.hue and req.hue in df.columns and req.hue != req.column:
            groups: Dict[str, List[Any]] = {}
            for grp, sub in df.groupby(df[req.hue].astype(str)):
                groups[str(grp)] = [_json_safe_value(v) for v in sub[req.column].dropna().tolist()]
            return {"kind": "numeric_grouped", "column": req.column, "groups": groups}
        return {
            "kind": "numeric",
            "column": req.column,
            "values": [_json_safe_value(v) for v in df[req.column].dropna().tolist()],
        }

    counts = df[req.column].astype(str).value_counts()
    return {
        "kind": "categorical",
        "column": req.column,
        "labels": counts.index.tolist(),
        "counts": [int(c) for c in counts.values],
    }


@app.post("/api/preprocess")
def run_preprocess(req: PreprocessRequest) -> Dict[str, Any]:
    df, _ = resolve_dataset(req.dataset_name, req.csv_text)
    try:
        before_df, after_df, summary = apply_dataset_cleaning(
            df,
            drop_duplicates=req.drop_duplicates,
            num_impute=req.num_impute,
            cat_impute=req.cat_impute,
            encoding_method=req.encoding_method,
            scaling_method=req.scaling_method,
            exclude_cols=req.exclude_cols,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    common_num = [
        c for c in before_df.select_dtypes(include=[np.number]).columns
        if c in after_df.columns and c not in req.exclude_cols
    ]
    dist_compare = {
        c: {
            "before": [_json_safe_value(v) for v in before_df[c].dropna().tolist()],
            "after": [_json_safe_value(v) for v in after_df[c].dropna().tolist()],
        }
        for c in common_num[:10]
    }

    return {
        "summary": summary,
        "before_preview": df_to_records(before_df, limit=15),
        "after_preview": df_to_records(after_df, limit=15),
        "after_columns": after_df.columns.tolist(),
        "after_csv": after_df.to_csv(index=False),
        "dist_compare": dist_compare,
    }


@app.post("/api/supervised")
def run_supervised(req: SupervisedRequest) -> Dict[str, Any]:
    df, _ = resolve_dataset(req.dataset_name, req.csv_text)
    try:
        res = run_supervised_experiment(
            df,
            features=req.features,
            target=req.target,
            algorithm=req.algorithm,
            test_size=req.test_size,
            scale_features=req.scale_features,
            knn_k=req.knn_k,
            max_depth=req.max_depth,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    custom_pred = None
    if req.custom_sample:
        sample_df = pd.DataFrame([req.custom_sample])[req.features]
        pred_raw = res["pipeline"].predict(sample_df)[0]
        if res["task"] == "Classification":
            cnames = res["class_names"]
            idx = int(pred_raw)
            label = cnames[idx] if idx < len(cnames) else str(pred_raw)
            prob = None
            if hasattr(res["pipeline"], "predict_proba"):
                prob = round(float(np.max(res["pipeline"].predict_proba(sample_df)[0])), 4)
            custom_pred = {"label": label, "confidence": prob}
        else:
            custom_pred = {"value": round(float(pred_raw), 4)}

    payload: Dict[str, Any] = {
        "task": res["task"],
        "algorithm": res["algorithm"],
        "metrics": {k: round(v, 4) for k, v in res["metrics"].items()},
        "train_rows": res["train_rows"],
        "test_rows": res["test_rows"],
        "predictions": df_to_records(res["predictions_df"], limit=30),
        "custom_prediction": custom_pred,
    }
    if res["task"] == "Classification":
        payload["confusion_matrix"] = res["confusion_matrix"].tolist()
        payload["class_names"] = res["class_names"]
    else:
        payload["y_test"] = [_json_safe_value(v) for v in res["y_test"]]
        payload["y_pred"] = [_json_safe_value(v) for v in res["y_pred"]]
    return payload


@app.post("/api/regression")
def run_regression(req: RegressionRequest) -> Dict[str, Any]:
    df, _ = resolve_dataset(req.dataset_name, req.csv_text)
    try:
        res = run_regression_analysis(
            df,
            features=req.features,
            target=req.target,
            test_size=req.test_size,
            scaling=req.scaling,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "metrics": {k: round(v, 4) for k, v in res["metrics"].items()},
        "intercept": round(res["intercept"], 4),
        "coefficients": df_to_records(res["coef_df"]),
        "is_univariate": res["is_univariate"],
        "x_label": req.features[0] if res["is_univariate"] else None,
        "x_test_1d": [_json_safe_value(v) for v in res["X_test"][req.features[0]].to_numpy()] if res["is_univariate"] else None,
        "y_test": [_json_safe_value(v) for v in res["y_test"]],
        "y_pred": [_json_safe_value(v) for v in res["y_pred"]],
        "predictions": df_to_records(res["predictions_df"], limit=30),
        "train_rows": res["train_rows"],
        "test_rows": res["test_rows"],
    }


@app.post("/api/logistic")
def run_logistic(req: LogisticRequest) -> Dict[str, Any]:
    df, _ = resolve_dataset(req.dataset_name, req.csv_text)
    try:
        bundle = train_binary_logistic_model(
            df,
            features=req.features,
            target=req.target,
            positive_class=req.positive_class,
            test_size=req.test_size,
            c_reg=req.c_reg,
        )
        eval_res = evaluate_at_threshold(bundle, threshold=req.threshold)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "metrics": {k: _json_safe_value(round(v, 4)) if not math.isnan(v) else None for k, v in eval_res["metrics"].items()},
        "confusion_matrix": eval_res["confusion_matrix"].tolist(),
        "class_names": eval_res["class_names"],
        "y_test": [int(v) for v in bundle["y_test"]],
        "y_prob": [round(float(v), 5) for v in bundle["y_prob"]],
        "z_scores": [round(float(v), 5) for v in bundle["z_scores"]],
        "positive_label": bundle["positive_label"],
        "negative_label": bundle["negative_label"],
        "predictions": df_to_records(eval_res["prob_df"], limit=30),
    }


@app.post("/api/clustering")
def run_clustering(req: ClusteringRequest) -> Dict[str, Any]:
    df, _ = resolve_dataset(req.dataset_name, req.csv_text)
    try:
        res = run_clustering_experiment(
            df,
            features=req.features,
            algorithm=req.algorithm,
            n_clusters=req.n_clusters,
            linkage_method=req.linkage_method,
            standardize=req.standardize,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    dendro_data = None
    if res["linkage_matrix"] is not None:
        d = dendrogram(res["linkage_matrix"], truncate_mode="lastp", p=24, no_plot=True)
        dendro_data = {
            "icoord": d["icoord"],
            "dcoord": d["dcoord"],
            "ivl": d["ivl"],
            "color_list": d["color_list"],
        }

    profile_df = res["profile_df"].reset_index()
    return {
        "algorithm": res["algorithm"],
        "metrics": {k: _json_safe_value(round(v, 4)) if v is not None else None for k, v in res["metrics"].items()},
        "x": [round(float(v), 4) for v in res["coords_2d"][:, 0]],
        "y": [round(float(v), 4) for v in res["coords_2d"][:, 1]],
        "labels": [int(v) for v in res["labels"]],
        "x_label": res["x_label"],
        "y_label": res["y_label"],
        "centroids_x": [round(float(v), 4) for v in res["centroids_2d"][:, 0]] if res["centroids_2d"] is not None else None,
        "centroids_y": [round(float(v), 4) for v in res["centroids_2d"][:, 1]] if res["centroids_2d"] is not None else None,
        "elbow": res["elbow"],
        "profiles": df_to_records(profile_df),
        "dendrogram": dendro_data,
    }


@app.post("/api/pca")
def run_pca(req: PCARequest) -> Dict[str, Any]:
    df, _ = resolve_dataset(req.dataset_name, req.csv_text)
    try:
        res = run_pca_analysis(
            df,
            features=req.features,
            n_components=req.n_components,
            standardize=req.standardize,
            color_col=req.color_col,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    loadings = res["loadings_df"].reset_index().rename(columns={"index": "Feature"})
    return {
        "pc_cols": res["pc_cols"],
        "pc_records": df_to_records(res["pc_df"]),
        "explained_ratio_selected": [round(float(v), 5) for v in res["explained_ratio_selected"]],
        "explained_ratio_full": [round(float(v), 5) for v in res["explained_ratio_full"]],
        "cumulative_variance": round(res["cumulative_variance"], 5),
        "loadings": df_to_records(loadings),
        "color_col": req.color_col,
    }


@app.post("/api/evaluate")
def run_evaluation(req: EvaluateRequest) -> Dict[str, Any]:
    df, _ = resolve_dataset(req.dataset_name, req.csv_text)
    try:
        if req.task_type == "Classification":
            if not req.target:
                raise ValueError("Please select a target variable.")
            res = compare_classification_models(
                df, req.features, req.target, test_size=req.test_size, knn_k=req.knn_k, max_depth=req.max_depth
            )
        elif req.task_type == "Regression":
            if not req.target:
                raise ValueError("Please select a target variable.")
            res = compare_regression_models(
                df, req.features, req.target, test_size=req.test_size, knn_k=req.knn_k, max_depth=req.max_depth
            )
        elif req.task_type == "Clustering":
            res = compare_clustering_models(df, req.features, n_clusters=req.n_clusters)
        else:
            raise ValueError(f"Unsupported task_type: {req.task_type}")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "task": res["task"],
        "best_model": res["best_model"],
        "results": df_to_records(res["results_df"]),
    }
