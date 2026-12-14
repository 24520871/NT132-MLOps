"""Forecast use case end to end on a tiny fixture CSV (test-only data; real training uses the Kaggle CSV)."""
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
from usecases.forecast import data
from usecases.forecast.features import add_calendar
from usecases.forecast.model import build_models

LENIENT = {"max_mae": 1e9, "max_rmse": 1e9, "max_rmse_rise_vs_production": 1e9}


def make_raw(days: int = 400, stores: int = 2, items: int = 3, seed: int = 0) -> pd.DataFrame:
    """Raw-format frame with weekly seasonality and store/item levels (unsorted, like a real export)."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2016-01-01", periods=days, freq="D")
    rows = [
        (d.strftime("%Y-%m-%d"), s, i, max(0, round(10 * s + 5 * i + 4 * (d.dayofweek >= 5) + rng.normal(0, 2))))
        for d in dates
        for s in range(1, stores + 1)
        for i in range(1, items + 1)
    ]
    return pd.DataFrame(rows, columns=["date", "store", "item", "sales"]).sample(frac=1, random_state=seed)


@pytest.fixture
def forecast_cfg(tmp_path, monkeypatch):
    path = tmp_path / "store_item_demand_train.csv"
    make_raw().to_csv(path, index=False)
    cfg = copy.deepcopy(load_config("forecast"))
    cfg["data"]["path"] = str(path)
    cfg["split"]["test_days"] = 30
    cfg["models"]["xgboost"].update(n_estimators=30, max_depth=3)
    monkeypatch.setenv("DATA_PATH", str(path))
    return cfg


def test_split_is_time_based(forecast_cfg):
    df = data.load_data(forecast_cfg)
    X_tr, X_te, _, y_te = data.split_data(df, forecast_cfg)
    assert X_tr["date"].max() < X_te["date"].min()
    assert X_te["date"].nunique() == 30 and len(y_te) == 30 * 2 * 3


def test_clean_rejects_bad_dates_and_duplicates():
    raw = make_raw(days=5)
    bad = raw.copy()
    bad.iloc[0, 0] = "2016-13-45"
    with pytest.raises(DataValidationError, match="not YYYY-MM-DD"):
        data.clean(bad)
    with pytest.raises(DataValidationError, match="duplicate"):
        data.clean(pd.concat([raw, raw.head(1)]))


def test_calendar_features():
    out = add_calendar(pd.DataFrame({"date": ["2017-12-31"], "store": [3], "item": [7]}))
    row = out.iloc[0]
    assert (row["year"], row["month"], row["dayofweek"], row["is_weekend"]) == (2017, 12, 6, 1)


def test_data_check_cli_passes(forecast_cfg):
    result = validate_dataset("forecast")
    assert result.passed, result.failures


def test_train_bootstrap_and_serve(mlflow_store, forecast_cfg):
    df = data.load_data(forecast_cfg)
    X_tr, X_te, y_tr, y_te = data.split_data(df, forecast_cfg)
    trained = run_training(forecast_cfg, build_models(forecast_cfg), X_tr, X_te, y_tr, y_te)
    assert {"mae", "rmse", "smape", "r2"} <= set(trained.metrics)
    assert trained.metrics["rmse"] == min(m["rmse"] for m in trained.all_metrics.values())
    assert trained.metrics["mae"] < 5  # the fixture is easy; a broken pipeline would be far off

    assert gate1_candidate(forecast_cfg["model_name"], LENIENT).decision.accepted
    assert bootstrap_production(forecast_cfg).decision.accepted

    api = TestClient(create_app(usecases=["forecast"]))
    r = api.post("/predict/forecast", json={"date": "2017-02-10", "store": 2, "item": 3, "days": 3})
    assert r.status_code == 200, r.text
    body = r.json()
    assert [f["date"] for f in body["forecasts"]] == ["2017-02-10", "2017-02-11", "2017-02-12"]
    assert all(f["sales"] >= 0 for f in body["forecasts"])
    assert body["total"] == pytest.approx(sum(f["sales"] for f in body["forecasts"]))
    assert body["model_version"] == trained.version
    assert value(api, "predictions_total", usecase="forecast", label="forecast") == 1
    assert value(api, "prediction_value_count", usecase="forecast") == 3  # one sample per forecast day
    assert api.post("/predict/forecast", json={"date": "2017-02-10", "store": 11, "item": 1}).status_code == 422
    assert api.post("/predict/forecast", json={"date": "nope", "store": 1, "item": 1}).status_code == 422
