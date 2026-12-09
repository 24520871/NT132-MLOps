from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mlops.monitoring import auto_rollback
from mlops.monitoring.auto_rollback import RollbackSignals, evaluate_rollback, run
from mlops.registry import rollback

NOW = datetime(2026, 12, 7, 12, 0, tzinfo=UTC)
CONFIG = {
    "model_name": "churn",
    "monitoring": {"recall_drop_threshold": 0.05},
    "rollback": {
        "cooldown_seconds": 3600,
        "window_hours": 24,
        "min_requests": 50,
        "baseline_error_rate": 0.01,
        "error_ratio": 2.0,
        "baseline_p95_seconds": 0.2,
        "latency_ratio": 2.0,
    },
}
HEALTHY = RollbackSignals(
    served_version="2",
    production_version="2",
    promoted_at=NOW - timedelta(hours=1),
    now=NOW,
    request_count=500,
    error_rate=0.005,
    p95_seconds=0.1,
    drift_simulated=0.0,
    current_recall=0.70,
    baseline_recall=0.72,
)


def test_healthy_model_is_left_alone():
    assert not evaluate_rollback(HEALTHY, CONFIG).should_rollback


@pytest.mark.parametrize(
    ("change", "condition"),
    [
        ({"error_rate": 0.05}, "error_rate"),
        ({"p95_seconds": 0.5}, "p95_latency"),
        ({"current_recall": 0.60}, "recall_drop"),
    ],
)
def test_each_trigger_requests_rollback(change, condition):
    decision = evaluate_rollback(replace(HEALTHY, **change), CONFIG)
    assert decision.should_rollback
    assert decision.conditions == (condition,)


def test_thresholds_are_strict_boundaries():
    at_limit = replace(HEALTHY, error_rate=0.02, p95_seconds=0.4, current_recall=0.67)
    assert not evaluate_rollback(at_limit, CONFIG).should_rollback


def test_low_traffic_ignores_error_and_latency_but_not_recall():
    bad = replace(HEALTHY, request_count=10, error_rate=0.9, p95_seconds=5.0)
    assert not evaluate_rollback(bad, CONFIG).should_rollback
    assert evaluate_rollback(replace(bad, current_recall=0.5), CONFIG).conditions == ("recall_drop",)


def test_simulated_or_unknown_recall_is_ignored():
    for simulated in (1.0, None):
        bad = replace(HEALTHY, drift_simulated=simulated, current_recall=0.1)
        assert not evaluate_rollback(bad, CONFIG).should_rollback


def test_feature_drift_is_not_a_rollback_trigger():
    """Drift means the data changed; it requests retraining (trigger_retrain), never a rollback."""
    assert not hasattr(HEALTHY, "drift_share")  # the rollback decision does not even see drift
    config = {**CONFIG, "rollback": {**CONFIG["rollback"], "max_drift_share": 0.5}}  # legacy key is ignored
    assert not evaluate_rollback(HEALTHY, config).should_rollback


@pytest.mark.parametrize(
    "change",
    [
        {"promoted_at": NOW - timedelta(hours=25)},   # window ended
        {"promoted_at": NOW + timedelta(hours=1)},    # clock nonsense
        {"promoted_at": None},                         # unknown window
        {"already_rolled_back": True},
        {"served_version": "1"},                       # API has not reloaded yet
        {"served_version": None},
        {"error_rate": float("nan")},
    ],
)
def test_guards_block_rollback_even_with_a_bad_signal(change):
    bad = replace(HEALTHY, p95_seconds=9.0, **change)
    if "error_rate" in change:
        bad = replace(bad, p95_seconds=None)
    assert not evaluate_rollback(bad, CONFIG).should_rollback


def test_missing_window_config_disables_auto_rollback():
    cfg = {**CONFIG, "rollback": {k: v for k, v in CONFIG["rollback"].items() if k != "window_hours"}}
    assert not evaluate_rollback(replace(HEALTHY, p95_seconds=9.0), cfg).should_rollback


@pytest.fixture
def registry(monkeypatch):
    client = Mock()
    aliases = {"production": SimpleNamespace(version="2"), "previous_production": SimpleNamespace(version="1")}
    client.get_model_version.return_value = SimpleNamespace(tags={})
    client.get_registered_model.return_value = SimpleNamespace(tags={})
    monkeypatch.setattr(rollback, "_client", lambda: client)
    monkeypatch.setattr(rollback, "_version_by_alias", lambda _c, _n, alias: aliases.get(alias))
    return client, aliases


BAD = replace(HEALTHY, p95_seconds=1.0)


def test_run_restores_previous_version(registry):
    client, _ = registry
    outcome = run(CONFIG, BAD)
    assert outcome["action"] == "rolled_back"
    assert (outcome["failed_version"], outcome["restored_version"]) == ("2", "1")
    client.set_registered_model_alias.assert_called_once_with("churn", "production", "1")


def test_run_without_previous_is_alert_only(registry):
    client, aliases = registry
    aliases["previous_production"] = None
    assert run(CONFIG, BAD)["action"] == "alert_only"
    client.set_registered_model_alias.assert_not_called()


def test_run_during_cooldown_is_alert_only(registry):
    client, _ = registry
    client.get_registered_model.return_value = SimpleNamespace(
        tags={rollback.LAST_ROLLBACK_AT: (datetime.now(UTC) - timedelta(seconds=60)).isoformat()}
    )
    assert run(CONFIG, BAD)["action"] == "alert_only"
    client.set_registered_model_alias.assert_not_called()


def test_run_does_nothing_when_healthy(registry):
    client, _ = registry
    assert run(CONFIG, HEALTHY)["action"] == "none"
    client.set_registered_model_alias.assert_not_called()


def test_rolled_back_version_is_not_rolled_back_twice(registry):
    client, _ = registry
    client.get_model_version.return_value = SimpleNamespace(tags={"rolled_back": "true"})
    assert run(CONFIG, BAD)["action"] == "alert_only"


def test_collect_signals_reads_registry_and_prometheus(monkeypatch):
    client = Mock()
    client.get_model_version.return_value = SimpleNamespace(
        tags={"promoted_at": NOW.isoformat(), "rolled_back": "false"}
    )
    monkeypatch.setattr(auto_rollback, "_client", lambda: client)
    monkeypatch.setattr(auto_rollback, "_version_by_alias", lambda *_: SimpleNamespace(version="2"))
    values = {
        "model_version_info": [{"metric": {"version": "2"}, "value": [0, "1"]}],
        "data_drift_simulated": [{"value": [0, "0"]}],
        "model_recall": [],
        auto_rollback.REQUESTS_QUERY: [{"value": [0, "100"]}],
        auto_rollback.ERROR_RATE_QUERY: [{"value": [0, "0.3"]}],
        auto_rollback.P95_QUERY: [],
    }
    monkeypatch.setattr(auto_rollback, "_query_prometheus", lambda _url, q: values.get(q, []))

    signals = auto_rollback.collect_rollback_signals(CONFIG, "http://prom")

    assert signals.served_version == signals.production_version == "2"
    assert signals.promoted_at == NOW
    assert signals.error_rate == 0.3 and signals.p95_seconds is None and signals.current_recall is None
