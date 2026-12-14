"""Decide whether a freshly promoted production model must be rolled back automatically (Stage I).

Runs inside the post-promote watch window (`rollback.window_hours` after the version's `promoted_at` tag).
Triggers (thresholds in the use case `config.yaml`, all proposals): 5xx rate or p95 latency above
`ratio * baseline`, recall drop vs. the gate-time recall. Safeguards: one rollback per version,
cooldown, and no `previous_production` -> alert only (all enforced by `registry.rollback.rollback_model`).
Missing, invalid or simulated metrics never trigger a rollback.
Feature drift is deliberately NOT a rollback trigger: it means the input data changed, which the previous
model does not fix either. Drift requests retraining instead (`monitoring.trigger_retrain`).

CLI (used by the Airflow `monitoring_dag`): prints one JSON line:
  {"action": "none" | "rolled_back" | "alert_only", "reason": ..., "conditions": [...], ...}
"""
import json
import logging
import math
import os
import sys
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Mapping

from mlops.config import load_config
from mlops.monitoring.trigger_retrain import (
    DEFAULT_PROMETHEUS_URL,
    MonitoringMetricsError,
    _baseline_recall,
    _first_value,
    _production_version,
    _query_prometheus,
)
from mlops.registry.promote import PRODUCTION, PROMOTED_AT_TAG, _client, _version_by_alias
from mlops.registry.rollback import ROLLED_BACK, RollbackError, rollback_model
from mlops import notify

log = logging.getLogger(__name__)

ERROR_RATE_QUERY = (
    'sum(rate(api_requests_total{status=~"5.."}[5m])) / sum(rate(api_requests_total[5m]))'
)
P95_QUERY = (
    "histogram_quantile(0.95, sum by (le) "
    '(rate(api_request_duration_seconds_bucket{endpoint="/predict/churn"}[5m])))'
)
REQUESTS_QUERY = "sum(increase(api_requests_total[5m]))"


@dataclass(frozen=True)
class RollbackSignals:
    """Observed values; None means unavailable (never treated as bad)."""

    served_version: str | None = None      # version the API reports serving (Prometheus)
    production_version: str | None = None  # version the registry's `production` alias points to
    promoted_at: datetime | None = None
    already_rolled_back: bool = False
    now: datetime | None = None
    request_count: float | None = None
    error_rate: float | None = None
    p95_seconds: float | None = None
    drift_simulated: float | None = None   # 1 = labeled metrics come from simulated replay data
    current_recall: float | None = None
    baseline_recall: float | None = None


@dataclass(frozen=True)
class RollbackDecision:
    should_rollback: bool
    reason: str
    conditions: tuple[str, ...] = ()


def _finite(value: float | None) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _positive(rollback_cfg: Mapping[str, object], key: str) -> float | None:
    value = rollback_cfg.get(key)
    return float(value) if _finite(value) and value > 0 else None


def evaluate_rollback(signals: RollbackSignals, config: Mapping[str, object]) -> RollbackDecision:
    """Pure decision function: no Prometheus, MLflow or Airflow access."""
    rollback_cfg = config.get("rollback", {})
    monitoring_cfg = config.get("monitoring", {})
    if not isinstance(rollback_cfg, Mapping) or not isinstance(monitoring_cfg, Mapping):
        return RollbackDecision(False, "Rollback configuration is invalid")

    window_hours = _positive(rollback_cfg, "window_hours")
    if window_hours is None:
        return RollbackDecision(False, "Automatic rollback is disabled: rollback.window_hours is not configured")
    if signals.promoted_at is None or signals.now is None:
        return RollbackDecision(False, "No promoted_at tag on production; the watch window is unknown")
    if signals.promoted_at.tzinfo is None or signals.now.tzinfo is None:
        return RollbackDecision(False, "promoted_at or now has no timezone")
    if signals.already_rolled_back:
        return RollbackDecision(False, "Production version was already rolled back")
    age = signals.now - signals.promoted_at
    if age < timedelta(0):
        return RollbackDecision(False, "promoted_at is in the future; ignoring")
    if age > timedelta(hours=window_hours):
        return RollbackDecision(False, f"Watch window of {window_hours:g} h has ended")
    if signals.production_version is None or signals.served_version != signals.production_version:
        return RollbackDecision(
            False,
            "The API is not serving the registry's production version yet; metrics belong to another model",
        )

    conditions: list[str] = []
    notes: list[str] = []

    # Traffic-based triggers: only with enough requests, otherwise the rates are noise.
    min_requests = _positive(rollback_cfg, "min_requests") or 1.0
    enough_traffic = _finite(signals.request_count) and signals.request_count >= min_requests
    if enough_traffic:
        base_err, err_ratio = _positive(rollback_cfg, "baseline_error_rate"), _positive(rollback_cfg, "error_ratio")
        if base_err and err_ratio and _finite(signals.error_rate) and signals.error_rate > base_err * err_ratio:
            conditions.append("error_rate")
            notes.append(f"5xx rate {signals.error_rate:.4f} > {base_err * err_ratio:.4f}")
        base_p95, lat_ratio = _positive(rollback_cfg, "baseline_p95_seconds"), _positive(rollback_cfg, "latency_ratio")
        if base_p95 and lat_ratio and _finite(signals.p95_seconds) and signals.p95_seconds > base_p95 * lat_ratio:
            conditions.append("p95_latency")
            notes.append(f"p95 {signals.p95_seconds:.3f}s > {base_p95 * lat_ratio:.3f}s")

    # The performance trigger ignores simulated replay metrics, like the retrain trigger does.
    if signals.drift_simulated == 0.0:
        drop = monitoring_cfg.get("recall_drop_threshold")
        if (
            _finite(drop)
            and _finite(signals.current_recall)
            and _finite(signals.baseline_recall)
            and signals.baseline_recall - signals.current_recall > drop
        ):
            conditions.append("recall_drop")
            notes.append(
                f"recall fell {signals.baseline_recall - signals.current_recall:.4f} below the gate-time value"
            )

    if conditions:
        return RollbackDecision(True, "; ".join(notes), tuple(conditions))
    return RollbackDecision(False, "No rollback condition met inside the watch window")


def _parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else None


def collect_rollback_signals(config: Mapping[str, object], prometheus_url: str | None = None) -> RollbackSignals:
    base_url = prometheus_url or os.getenv("PROMETHEUS_URL", DEFAULT_PROMETHEUS_URL)
    model_name = str(config["model_name"])
    try:
        client = _client()
        production = _version_by_alias(client, model_name, PRODUCTION)
        tags = client.get_model_version(model_name, production.version).tags if production is not None else {}
    except Exception as exc:
        raise MonitoringMetricsError(f"Could not read the production version: {type(exc).__name__}") from exc

    info = _query_prometheus(base_url, "model_version_info")
    simulated = _first_value(_query_prometheus(base_url, "data_drift_simulated"))
    current_recall = _first_value(_query_prometheus(base_url, "model_recall")) if simulated == 0.0 else None
    return RollbackSignals(
        served_version=_production_version(info),
        production_version=str(production.version) if production is not None else None,
        promoted_at=_parse_time(tags.get(PROMOTED_AT_TAG)),
        already_rolled_back=str(tags.get(ROLLED_BACK, "")).lower() == "true",
        now=datetime.now(UTC),
        request_count=_first_value(_query_prometheus(base_url, REQUESTS_QUERY)),
        error_rate=_first_value(_query_prometheus(base_url, ERROR_RATE_QUERY)),
        p95_seconds=_first_value(_query_prometheus(base_url, P95_QUERY)),
        drift_simulated=simulated,
        current_recall=current_recall,
        baseline_recall=_baseline_recall(info, model_name) if current_recall is not None else None,
    )


def run(config: Mapping[str, object], signals: RollbackSignals) -> dict:
    """Evaluate and, if warranted, roll back. Returns the JSON-serializable outcome."""
    decision = evaluate_rollback(signals, config)
    outcome = {
        "action": "none",
        "reason": decision.reason,
        "conditions": list(decision.conditions),
        "failed_version": signals.production_version,
        "restored_version": None,
    }
    if not decision.should_rollback:
        return outcome
    cooldown = config.get("rollback", {}).get("cooldown_seconds")
    try:
        result = rollback_model(
            str(config["model_name"]), "auto rollback: " + decision.reason, cooldown
        )
    except RollbackError as exc:  # cooldown, repeated rollback, registry error: a human must look
        outcome.update(action="alert_only", reason=f"Rollback needed but blocked: {exc}")
        return outcome
    if not result.rolled_back:  # e.g. no previous_production
        outcome.update(action="alert_only", reason=f"Rollback needed but not done: {result.warning}")
        return outcome
    outcome.update(action="rolled_back", restored_version=result.restored_version)
    return outcome


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    usecase = sys.argv[1] if len(sys.argv) > 1 else "churn"
    try:
        config = load_config(usecase)
        outcome = run(config, collect_rollback_signals(config))
    except (MonitoringMetricsError, KeyError, OSError) as exc:
        log.error("Rollback decision could not be evaluated: %s", exc)
        sys.exit(2)
    print(json.dumps(outcome, sort_keys=True))
    model = str(config["model_name"])
    if outcome["action"] == "rolled_back":
        notify.send(
            f"{model} rolled back v{outcome['failed_version']} -> v{outcome['restored_version']}",
            f"Automatic rollback. Reason: {outcome['reason']}\nThe API reloads the restored version.",
        )
    elif outcome["action"] == "alert_only":
        notify.send(
            f"{model} needs a rollback that could not be done",
            f"Production v{outcome['failed_version']} is still served. {outcome['reason']}\n\n"
            "A person must decide: keep it, train and approve a better model (promote_dag), "
            "or stop serving this use case (SERVE_USECASES).",
        )


if __name__ == "__main__":
    main()
