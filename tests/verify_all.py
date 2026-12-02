"""End-to-end verification tests for ML Lab FastAPI backend & ML modules."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient

from app import app
from utils.helpers import BUILTIN_DATASETS, load_builtin_dataset


def main() -> None:
    client = TestClient(app)

    # 1. Root HTML & Health & Bootstrap
    r_home = client.get("/")
    assert r_home.status_code == 200 and "ML Lab" in r_home.text
    r_health = client.get("/api/health")
    assert r_health.status_code == 200 and r_health.json()["status"] == "ok"
    r_boot = client.get("/api/bootstrap")
    assert r_boot.status_code == 200 and len(r_boot.json()["concepts"]) == 8
    print("[PASS] FastAPI root HTML, /api/health, and /api/bootstrap verified.")

    # 2. Inspect all built-in datasets + distributions
    for ds_name in BUILTIN_DATASETS:
        r_ins = client.post("/api/dataset/inspect", json={"dataset_name": ds_name})
        assert r_ins.status_code == 200, f"Inspect failed for {ds_name}: {r_ins.text}"
        first_col = r_ins.json()["columns"][0]
        r_dist = client.post("/api/dataset/distribution", json={"dataset_name": ds_name, "column": first_col})
        assert r_dist.status_code == 200
    print("[PASS] All 5 datasets inspected and distribution endpoints verified.")

    # 3. Preprocessing on dirty dataset (plus CSV pass-through test)
    dirty_name = "Customer Churn Sample (Dirty / Mixed Types)"
    r_prep = client.post(
        "/api/preprocess",
        json={
            "dataset_name": dirty_name,
            "drop_duplicates": True,
            "num_impute": "median",
            "cat_impute": "most_frequent",
            "encoding_method": "One-Hot Encoding",
            "scaling_method": "Standardization (Z-Score)",
            "exclude_cols": ["churn"],
        },
    )
    assert r_prep.status_code == 200
    prep_data = r_prep.json()
    assert prep_data["summary"]["duplicates_removed"] > 0
    assert prep_data["summary"]["missing_after"] == 0
    assert len(prep_data["after_csv"]) > 100
    print("[PASS] /api/preprocess verified (duplicates removed, nulls imputed, CSV returned).")

    # 4. Supervised Learning + Custom Live Prediction
    iris_df, iris_meta = load_builtin_dataset("Iris (Classification)")
    iris_feats = [c for c in iris_df.columns if c != iris_meta["target"]]
    sample = {f: float(iris_df[f].median()) for f in iris_feats}
    for algo in ["Logistic Regression", "K-Nearest Neighbors (KNN)", "Decision Tree Classification"]:
        r_sup = client.post(
            "/api/supervised",
            json={
                "dataset_name": "Iris (Classification)",
                "features": iris_feats,
                "target": iris_meta["target"],
                "algorithm": algo,
                "custom_sample": sample,
            },
        )
        assert r_sup.status_code == 200, r_sup.text
        body = r_sup.json()
        assert body["metrics"]["Accuracy"] > 0.8
        assert body["custom_prediction"]["label"] in body["class_names"]
    print("[PASS] /api/supervised verified across classifiers + custom sample prediction.")

    # 5. Regression Analysis
    diab_df, diab_meta = load_builtin_dataset("Diabetes (Regression)")
    r_reg = client.post(
        "/api/regression",
        json={
            "dataset_name": "Diabetes (Regression)",
            "features": ["bmi"],
            "target": diab_meta["target"],
        },
    )
    assert r_reg.status_code == 200
    assert r_reg.json()["is_univariate"] is True
    assert r_reg.json()["metrics"]["RMSE"] > 0
    print("[PASS] /api/regression verified.")

    # 6. Logistic Regression
    bc_df, bc_meta = load_builtin_dataset("Breast Cancer (Binary Classification)")
    bc_feats = [c for c in bc_df.columns if c != bc_meta["target"]]
    r_log = client.post(
        "/api/logistic",
        json={
            "dataset_name": "Breast Cancer (Binary Classification)",
            "features": bc_feats,
            "target": bc_meta["target"],
            "positive_class": "malignant",
            "threshold": 0.4,
        },
    )
    assert r_log.status_code == 200
    assert r_log.json()["metrics"]["Accuracy"] > 0.9
    print("[PASS] /api/logistic verified.")

    # 7. Clustering (K-Means + Hierarchical with Dendrogram)
    r_km = client.post(
        "/api/clustering",
        json={"dataset_name": "Iris (Classification)", "features": iris_feats, "algorithm": "K-Means Clustering", "n_clusters": 3},
    )
    r_hc = client.post(
        "/api/clustering",
        json={"dataset_name": "Iris (Classification)", "features": iris_feats, "algorithm": "Hierarchical Clustering", "n_clusters": 3},
    )
    assert r_km.status_code == 200 and r_km.json()["centroids_x"] is not None
    assert r_hc.status_code == 200 and r_hc.json()["dendrogram"] is not None
    print("[PASS] /api/clustering (K-Means + Hierarchical Dendrogram) verified.")

    # 8. PCA
    r_pca = client.post(
        "/api/pca",
        json={"dataset_name": "Breast Cancer (Binary Classification)", "features": bc_feats, "n_components": 3, "color_col": bc_meta["target"]},
    )
    assert r_pca.status_code == 200 and r_pca.json()["cumulative_variance"] > 0.65
    print("[PASS] /api/pca verified.")

    # 9. Model Evaluation (Classification, Regression, Clustering)
    diab_feats = [c for c in diab_df.columns if c != diab_meta["target"]]
    r_ev_c = client.post("/api/evaluate", json={"dataset_name": "Iris (Classification)", "task_type": "Classification", "features": iris_feats, "target": iris_meta["target"]})
    r_ev_r = client.post("/api/evaluate", json={"dataset_name": "Diabetes (Regression)", "task_type": "Regression", "features": diab_feats, "target": diab_meta["target"]})
    r_ev_u = client.post("/api/evaluate", json={"dataset_name": "Iris (Classification)", "task_type": "Clustering", "features": iris_feats, "n_clusters": 3})
    assert r_ev_c.status_code == 200 and r_ev_r.status_code == 200 and r_ev_u.status_code == 200
    print("[PASS] /api/evaluate verified across Classification, Regression, and Clustering.")


if __name__ == "__main__":
    main()
