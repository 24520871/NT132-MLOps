"""Fraud use case end to end on a tiny fixture CSV (test-only data; real training uses creditcard.csv)."""
import copy

import mlflow
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from mlflow.tracking import MlflowClient

from mlops.config import load_config
from mlops.data.check import validate_dataset
from mlops.data.validation import DataValidationError
from mlops.registry.promote import (
    BOOTSTRAP_TAG,
    PRODUCTION,
    STAGING,
    bootstrap_production,
    gate1_candidate,
    gate2_staging,
    promote_staging,
)
from mlops.serving.app import create_app
from tests.integration.test_api_metrics import value
from mlops.training.runner import run_training
from usecases.fraud import data
from usecases.fraud.model import build_models
from usecases.fraud.schema import PCA_COLUMNS

LENIENT = {"min_pr_auc": 0.0, "min_recall": 0.0, "max_pr_auc_drop_vs_production": 1.0}


def make_raw(n: int = 1200, seed: int = 0) -> pd.DataFrame:
    """Raw-format frame (Time, V1..V28, Amount, Class as OpenML-style '0'/'1' strings)."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, 28)), columns=PCA_COLUMNS)
    df.insert(0, "Time", np.arange(n, dtype=float))
    df["Amount"] = rng.exponential(80, n).round(2)
    score = -1.5 * df["V14"] + df["V4"] + rng.normal(0, 0.5, n)
    df["Class"] = np.where(score > np.quantile(score, 0.9), "'1'", "'0'")
    return df


@pytest.fixture
def fraud_cfg(tmp_path, monkeypatch):
    path = tmp_path / "creditcard.csv"
    make_raw().to_csv(path, index=False)
    cfg = copy.deepcopy(load_config("fraud"))
    cfg["data"]["path"] = str(path)
    cfg["models"]["xgboost"].update(n_estimators=20, max_depth=2)
    cfg["models"]["logreg"].update(max_iter=300)
    monkeypatch.setenv("DATA_PATH", str(path))  # for the data-check CLI, which reloads the config
    return cfg


def test_clean_drops_time_and_maps_target():
    df = data.clean(make_raw(50))
    assert "Time" not in df.columns
    assert set(df["Class"].unique()) <= {0, 1}
    assert list(df.columns[:-1]) == PCA_COLUMNS + ["Amount"]


def test_clean_rejects_bad_target():
    raw = make_raw(50)
    raw.loc[0, "Class"] = "maybe"
    with pytest.raises(DataValidationError):
        data.clean(raw)


def test_missing_file_fails_loudly(fraud_cfg, tmp_path):
    fraud_cfg["data"]["path"] = str(tmp_path / "nope.csv")
    with pytest.raises(FileNotFoundError, match="never falls back to synthetic"):
        data.load_data(fraud_cfg)


def test_data_check_cli_passes(fraud_cfg):
    result = validate_dataset("fraud")
    assert result.passed, result.failures
    assert result.rows == 1200


def test_train_bootstrap_promote_and_serve(mlflow_store, fraud_cfg):
    df = data.load_data(fraud_cfg)
    X_tr, X_te, y_tr, y_te = data.split_data(df, fraud_cfg)
    first = run_training(fraud_cfg, build_models(fraud_cfg, y_tr), X_tr, X_te, y_tr, y_te)
    assert {"pr_auc", "auc", "recall"} <= set(first.metrics)
    assert first.metrics["pr_auc"] == max(m["pr_auc"] for m in first.all_metrics.values())

    name = fraud_cfg["model_name"]
    client = MlflowClient()
    # Gate 2 needs a baseline, so the first version reaches production only via bootstrap.
    assert gate1_candidate(name, LENIENT).decision.accepted
    assert not gate2_staging(fraud_cfg).decision.accepted
    boot = bootstrap_production(fraud_cfg)
    assert boot.decision.accepted, boot.decision.summary()
    assert str(client.get_model_version_by_alias(name, PRODUCTION).version) == first.version
    assert client.get_model_version(name, first.version).tags[BOOTSTRAP_TAG] == "first_production"
    with pytest.raises(mlflow.exceptions.MlflowException):
        client.get_model_version_by_alias(name, STAGING)

    # The second model goes through the normal flow; bootstrap refuses once production exists.
    second = run_training(fraud_cfg, build_models(fraud_cfg, y_tr), X_tr, X_te, y_tr, y_te)
    assert gate1_candidate(name, LENIENT).decision.accepted
    assert not bootstrap_production(fraud_cfg).decision.accepted
    assert gate2_staging(fraud_cfg).decision.accepted
    assert promote_staging(name).decision.accepted
    assert str(client.get_model_version_by_alias(name, PRODUCTION).version) == second.version

    api = TestClient(create_app(usecases=["fraud"]))
    sample = X_te.iloc[0].to_dict()
    r = api.post("/predict/fraud", json=sample)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["label"] == ("fraud" if body["prediction"] else "legit")
    assert 0 <= body["probability"] <= 1 and body["model_version"] == second.version
    assert api.get("/ready/fraud").json()["model_version"] == second.version
    assert value(api, "predictions_total", usecase="fraud", label=body["label"]) == 1
    assert value(api, "prediction_probability_count", usecase="fraud") == 1
    assert api.post("/predict/fraud", json={**sample, "Amount": -1}).status_code == 422
    assert api.post("/predict/fraud", json={**sample, "extra": 1}).status_code == 422
    assert api.get("/ready/churn").status_code == 404
