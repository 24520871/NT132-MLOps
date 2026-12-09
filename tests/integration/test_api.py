"""API contract tests against an isolated MLflow store (train + promote a tiny model)."""
import mlflow
import pytest
from fastapi.testclient import TestClient
from mlflow.tracking import MlflowClient

from mlops.registry.promote import (
    PRODUCTION,
    gate1_candidate,
    gate2_staging,
    promote_staging,
)
from mlops.serving.app import create_app
from mlops.serving.prediction_log import PredictionLog, read_ground_truth, read_prediction_log
from mlops.serving.router import ModelRouter
from mlops.training.runner import run_training
from tests.conftest import make_raw_frame, small_cfg
from usecases.churn import data
from usecases.churn.model import build_models

LENIENT = {"min_auc": 0.0, "min_recall": 0.0, "max_auc_drop_vs_production": 1.0}

SAMPLE = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No", "tenure": 5,
    "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
    "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "Yes", "StreamingMovies": "Yes", "Contract": "Month-to-month",
    "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
    "MonthlyCharges": 89.5, "TotalCharges": 447.5,
}  # fmt: skip


def _train_and_promote(cfg, seed=0):
    df = data.clean(make_raw_frame(n=600, seed=seed))
    X_tr, X_te, y_tr, y_te = data.split_data(df, cfg)
    trained = run_training(cfg, build_models(cfg, y_tr), X_tr, X_te, y_tr, y_te)
    client = MlflowClient()
    try:
        client.get_model_version_by_alias(cfg["model_name"], PRODUCTION)
    except mlflow.exceptions.MlflowException:
        # Gate 2 requires a baseline; seed the first test model as the baseline.
        client.set_registered_model_alias(cfg["model_name"], PRODUCTION, trained.version)
    test_gate = {**cfg["gate"], **LENIENT}
    assert gate1_candidate(cfg["model_name"], test_gate).decision.accepted
    assert gate2_staging(cfg).decision.accepted
    assert promote_staging(cfg["model_name"]).decision.accepted


def _use_store(monkeypatch, tmp_path):
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("MLFLOW_ARTIFACT_ROOT", (tmp_path / "artifacts").as_posix())
    mlflow.set_tracking_uri(uri)


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    """One store with a promoted v1, shared by the tests in this module."""
    mp = pytest.MonkeyPatch()
    _use_store(mp, tmp_path_factory.mktemp("served"))
    cfg = small_cfg()
    _train_and_promote(cfg)
    yield TestClient(create_app(ModelRouter(cfg["model_name"]), cfg)), cfg
    mp.undo()


@pytest.fixture
def empty_client(mlflow_store, churn_cfg):
    return TestClient(create_app(ModelRouter(churn_cfg["model_name"]), churn_cfg))


def test_health_is_up_without_a_model(empty_client):
    r = empty_client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_ready_503_without_production_model(empty_client):
    r = empty_client.get("/ready")
    assert r.status_code == 503
    assert "Train and promote" in r.json()["detail"]


def test_predict_503_without_production_model(empty_client):
    r = empty_client.post("/predict/churn", json=SAMPLE)
    assert r.status_code == 503
    assert "promote" in r.json()["detail"]


def test_admin_reload_503_without_production_model(empty_client, monkeypatch):
    monkeypatch.delenv("ADMIN_TOKEN", raising=False)
    response = empty_client.post("/admin/reload")
    assert response.status_code == 503


def test_admin_reload_requires_token_when_configured(served, monkeypatch):
    client, _ = served
    monkeypatch.setenv("ADMIN_TOKEN", "reload-secret")

    assert client.post("/admin/reload").status_code == 401
    assert client.post("/admin/reload", headers={"X-Admin-Token": "wrong"}).status_code == 401
    response = client.post("/admin/reload", headers={"X-Admin-Token": "reload-secret"})
    assert response.status_code == 200
    assert response.json()["status"] == "reloaded"


def test_ready_200_with_model(served):
    client, _ = served
    r = client.get("/ready")
    assert r.status_code == 200
    assert r.json()["model_version"] == "1" and r.json()["status"] == "ready"


def test_valid_prediction(served):
    client, cfg = served
    r = client.post("/predict/churn", json=SAMPLE)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["probability"] <= 1.0
    assert body["prediction"] == int(body["probability"] >= cfg["threshold"])
    assert body["label"] == ("churn" if body["prediction"] else "no_churn")
    assert body["model_version"] == "1" and body["model_name"] == "churn"


def test_prediction_is_deterministic(served):
    client, _ = served
    a = client.post("/predict/churn", json=SAMPLE).json()
    b = client.post("/predict/churn", json=SAMPLE).json()
    assert a == b


@pytest.mark.parametrize(
    "mutate",
    [
        lambda p: p.pop("Contract"),                          # missing field
        lambda p: p.update(Contract="Three year"),            # bad category
        lambda p: p.update(tenure=-1),                        # below range
        lambda p: p.update(tenure=500),                       # above range
        lambda p: p.update(MonthlyCharges="abc"),             # wrong type
        lambda p: p.update(SeniorCitizen=2),                  # not 0/1
        lambda p: p.update(unexpected_field=1),               # extra field
    ],
)
def test_invalid_requests_return_422(served, mutate):
    client, _ = served
    payload = dict(SAMPLE)
    mutate(payload)
    assert client.post("/predict/churn", json=payload).status_code == 422


def test_empty_body_returns_422(served):
    client, _ = served
    assert client.post("/predict/churn", json={}).status_code == 422


def test_docs_available(served):
    client, _ = served
    assert client.get("/docs").status_code == 200
    assert "/predict/churn" in client.get("/openapi.json").json()["paths"]


def test_admin_reload_picks_up_new_production_version(served):
    client, cfg = served
    _train_and_promote(cfg, seed=3)  # promotes v2
    response = client.post("/admin/reload")
    assert response.status_code == 200 and response.json()["model_version"] == "2"
    assert client.post("/predict/churn", json=SAMPLE).json()["model_version"] == "2"
    assert client.get("/ready").json()["model_version"] == "2"


def test_router_polls_alias_and_caches_between_polls(mlflow_store, churn_cfg):
    name = churn_cfg["model_name"]
    _train_and_promote(churn_cfg)
    polling = ModelRouter(name, poll_seconds=0)
    cached = ModelRouter(name, poll_seconds=3600)
    assert polling.get()[1] == "1" and cached.get()[1] == "1"

    _train_and_promote(churn_cfg, seed=5)

    assert polling.get()[1] == "2"
    assert cached.get()[1] == "1"
    assert cached.reload()[1] == "2"


def test_request_id_and_delayed_feedback_are_logged(served, tmp_path, monkeypatch):
    _, cfg = served
    monkeypatch.delenv("ADMIN_TOKEN", raising=False)
    plog = PredictionLog(tmp_path / "predictions.jsonl")
    client = TestClient(create_app(ModelRouter(cfg["model_name"]), cfg, prediction_log=plog))

    assert client.post("/predict/churn", json=SAMPLE, headers={"X-Request-ID": "cust-1"}).status_code == 200
    assert client.post("/predict/churn", json=SAMPLE).status_code == 200  # the id is optional
    logged = read_prediction_log(plog.path)
    assert logged["request_id"].iloc[0] == "cust-1" and logged["request_id"].isna().iloc[1]

    r = client.post("/feedback/churn", json={"request_id": "cust-1", "actual": 1})
    assert r.status_code == 200 and r.json()["status"] == "recorded"
    labels = read_ground_truth(plog.ground_truth_path)
    assert labels[["model_name", "request_id", "actual"]].values.tolist() == [["churn", "cust-1", 1]]

    assert client.post("/feedback/churn", json={"request_id": "cust-1", "actual": 2}).status_code == 422
    assert client.post("/feedback/fraud", json={"request_id": "cust-1", "actual": 1}).status_code == 404


def test_feedback_needs_logging_and_the_admin_token(served, tmp_path, monkeypatch):
    client, cfg = served  # this app has no prediction log
    monkeypatch.delenv("ADMIN_TOKEN", raising=False)
    assert client.post("/feedback/churn", json={"request_id": "a", "actual": 0}).status_code == 503

    monkeypatch.setenv("ADMIN_TOKEN", "secret")
    logged = TestClient(create_app(ModelRouter(cfg["model_name"]), cfg, prediction_log=PredictionLog(tmp_path / "p.jsonl")))
    assert logged.post("/feedback/churn", json={"request_id": "a", "actual": 0}).status_code == 401
    ok = logged.post("/feedback/churn", json={"request_id": "a", "actual": 0}, headers={"X-Admin-Token": "secret"})
    assert ok.status_code == 200
