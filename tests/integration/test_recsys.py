"""Recsys use case end to end on a tiny fixture CSV (test-only data; real training uses MovieLens)."""
import copy

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from mlops.config import load_config
from mlops.data.check import validate_dataset
from mlops.data.validation import DataValidationError
from mlops.registry.promote import bootstrap_production, gate1_candidate
from mlops.serving.app import create_app
from tests.integration.test_api_metrics import value
from mlops.training.runner import run_training
from usecases.recsys import data
from usecases.recsys.model import PopularityRecommender, SVDRecommender, build_models

LENIENT = {"min_precision_at_k": 0.0, "max_precision_at_k_drop_vs_production": 1.0}


def make_ratings(users: int = 60, items: int = 40, per_user: int = 20, seed: int = 0) -> pd.DataFrame:
    """Two taste groups: even users like even movies, odd users like odd movies."""
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(1, users + 1):
        for i in rng.choice(np.arange(1, items + 1), per_user, replace=False):
            liked = (u % 2) == (i % 2)
            rows.append((u, int(i), float(rng.choice([4.0, 4.5, 5.0]) if liked else rng.choice([1.0, 2.0])), 0))
    return pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"])


@pytest.fixture
def recsys_cfg(tmp_path, monkeypatch):
    ratings = tmp_path / "ratings.csv"
    movies = tmp_path / "movies.csv"
    make_ratings().to_csv(ratings, index=False)
    pd.DataFrame({"movieId": range(1, 41), "title": [f"Movie {i}" for i in range(1, 41)]}).to_csv(
        movies, index=False
    )
    cfg = copy.deepcopy(load_config("recsys"))
    cfg["data"].update(path=str(ratings), items_path=str(movies))
    cfg["ranking"]["k"] = 5
    cfg["models"]["svd"]["n_components"] = 4
    monkeypatch.setenv("DATA_PATH", str(ratings))
    return cfg


def test_recommendations_exclude_seen_items_and_cold_start_uses_popularity():
    df = make_ratings()
    X, y = df[["userId", "movieId"]], df["rating"]
    model = SVDRecommender(n_components=4).fit(X, y)
    seen = set(df.loc[df.userId == 2, "movieId"])
    recs = model.recommend([2], 5)[2]
    assert len(recs) == 5 and not seen & set(recs)
    assert all(i % 2 == 0 for i in recs)  # learned the taste group
    popular = PopularityRecommender().fit(X, y)
    assert [m for m, _ in model.recommend_one(9999, 3)] == [m for m, _ in popular.recommend_one(9999, 3)]
    assert np.isfinite(model.predict(pd.DataFrame({"userId": [1, 9999], "movieId": [3, 777]}))).all()


def test_clean_rejects_duplicates_and_drops_sparse_users():
    df = make_ratings(users=3, per_user=6)
    with pytest.raises(DataValidationError, match="duplicate"):
        data.clean(pd.concat([df, df.head(1)]))
    sparse = pd.concat([df, pd.DataFrame([{"userId": 99, "movieId": 1, "rating": 5.0, "timestamp": 0}])])
    assert 99 not in set(data.clean(sparse, min_user_ratings=5)["userId"])


def test_data_check_cli_passes(recsys_cfg):
    result = validate_dataset("recsys")
    assert result.passed, result.failures


def test_train_bootstrap_and_serve(mlflow_store, recsys_cfg):
    df = data.load_data(recsys_cfg)
    X_tr, X_te, y_tr, y_te = data.split_data(df, recsys_cfg)
    assert set(X_tr["userId"]) == set(X_te["userId"])
    trained = run_training(recsys_cfg, build_models(recsys_cfg), X_tr, X_te, y_tr, y_te)
    assert {"precision_at_k", "recall_at_k", "ndcg_at_k"} <= set(trained.metrics)
    assert trained.best_model == "svd"
    assert trained.metrics["precision_at_k"] > trained.all_metrics["popularity"]["precision_at_k"]

    assert gate1_candidate(recsys_cfg["model_name"], LENIENT).decision.accepted
    assert bootstrap_production(recsys_cfg).decision.accepted

    api = TestClient(create_app(usecases=["recsys"]))
    body = api.post("/predict/recsys", json={"user_id": 2, "k": 3}).json()
    assert body["known_user"] and len(body["recommendations"]) == 3
    assert body["recommendations"][0]["title"].startswith("Movie ")
    cold = api.post("/predict/recsys", json={"user_id": 5000}).json()
    assert not cold["known_user"] and len(cold["recommendations"]) == 10
    assert value(api, "predictions_total", usecase="recsys", label="known_user") == 1
    assert value(api, "predictions_total", usecase="recsys", label="cold_start") == 1
    assert api.post("/predict/recsys", json={"user_id": 0}).status_code == 422
    assert api.post("/predict/recsys", json={"user_id": 1, "k": 500}).status_code == 422
