"""Observed feature drift: the training features vs. the most recent requests the API actually served.

This is the real-traffic counterpart of `scripts/replay_drift.py` (which is simulated and ignored by
rollback/retraining). Reference = the use case's training split (same config and seed as training);
current = the last `monitoring.drift_window_rows` rows of the prediction log for this model.
Writes the Prometheus textfile (`data_drift_share`, `data_drift_detected`, `data_drift_simulated=0`)
that node-exporter exposes and `monitoring_dag` / Grafana read, plus an HTML report.

Too few logged requests (`monitoring.drift_min_rows`) means "unknown", never "no drift": the old metrics
file is removed so a stale result cannot keep triggering retraining.

Recall/AUC (`model_recall`, `model_auc`): computed on the last `monitoring.performance_window_rows`
requests served by the newest model version that have a delayed label in `ground_truth.jsonl`
(from `POST /feedback/<usecase>`), joined on request_id. Fewer than `monitoring.performance_min_rows`
labeled requests -> no performance metric.

CLI (first task of the Airflow `monitoring_dag`):  python -m mlops.monitoring.observe_drift churn
Prints one JSON line: {"status": "ok" | "insufficient_data", "rows": ..., "drift_share": ..., ...}
"""
import argparse
import importlib
import json
import logging
import os
import sys
from pathlib import Path
from typing import Mapping, Sequence

import pandas as pd

from mlops.config import load_config, resolve_path
from mlops.monitoring.drift import detect_drift, write_html_report, write_prometheus_metrics
from mlops.monitoring.perf_monitor import PerformanceResult, evaluate_performance
from mlops.serving.prediction_log import GROUND_TRUTH_FILE, read_ground_truth, read_prediction_log

log = logging.getLogger(__name__)

DEFAULT_LOG = "reports/prediction_log/predictions.jsonl"
DEFAULT_METRICS = "reports/metrics/drift.prom"
DEFAULT_REPORT_DIR = "reports/drift"
DEFAULTS = {
    "drift_window_rows": 500,
    "drift_min_rows": 100,
    "drift_share_threshold": 0.5,
    "p_value_threshold": 0.05,
    "performance_min_rows": 50,
    "performance_window_rows": 1500,
}


def _settings(config: Mapping[str, object]) -> dict:
    monitoring = config.get("monitoring") or {}
    return {key: monitoring.get(key, default) for key, default in DEFAULTS.items()}


def _window(prediction_log: pd.DataFrame, model_name: str, features: Sequence[str], window: int) -> pd.DataFrame:
    """The last `window` logged rows for `model_name` (all columns), oldest first."""
    if prediction_log.empty or "model_name" not in prediction_log.columns:
        return pd.DataFrame(columns=list(features))
    rows = prediction_log[prediction_log["model_name"] == model_name].sort_values("ts").tail(window)
    missing = [col for col in features if col not in rows.columns]
    if missing:
        raise ValueError(f"prediction log has no column(s) {missing}")
    return rows.reset_index(drop=True)


def recent_requests(prediction_log: pd.DataFrame, model_name: str, features: Sequence[str], window: int) -> pd.DataFrame:
    """The last `window` logged requests for `model_name`, feature columns only, oldest first."""
    return _window(prediction_log, model_name, features, window)[list(features)]


def labeled_performance(
    window_rows: pd.DataFrame, ground_truth: pd.DataFrame, model_name: str, min_rows: int
) -> tuple[PerformanceResult | None, str | None]:
    """Recall/AUC of the newest served version on its labeled requests; (None, reason) when not enough."""
    if window_rows.empty or "request_id" not in window_rows.columns or ground_truth.empty:
        return None, "no labeled requests (send X-Request-ID, then POST /feedback)"
    version = str(window_rows["model_version"].iloc[-1])
    rows = window_rows[(window_rows["model_version"].astype(str) == version) & window_rows["request_id"].notna()]
    labels = ground_truth[ground_truth["model_name"] == model_name][["request_id", "actual"]]
    joined = rows.merge(labels, on="request_id", how="inner").rename(columns={"actual": "y_true"})
    if len(joined) < min_rows:
        return None, f"{len(joined)} labeled requests for v{version}, need {min_rows}"
    result = evaluate_performance(joined[["y_true", "prediction", "probability"]])
    return result, None if result.available else result.reason


def observe(
    reference: pd.DataFrame,
    prediction_log: pd.DataFrame,
    config: Mapping[str, object],
    metrics_path: str | Path,
    report_path: str | Path,
    ground_truth: pd.DataFrame | None = None,
) -> dict:
    """Compare and export. `reference` holds exactly the feature columns the model was trained on."""
    settings = _settings(config)
    model_name = str(config["model_name"])
    window_rows = _window(prediction_log, model_name, list(reference.columns), int(settings["drift_window_rows"]))
    current = window_rows[list(reference.columns)]
    metrics_path = Path(metrics_path)
    if len(current) < int(settings["drift_min_rows"]):
        metrics_path.unlink(missing_ok=True)  # unknown, not "no drift": drop any stale result
        return {
            "status": "insufficient_data",
            "rows": len(current),
            "min_rows": int(settings["drift_min_rows"]),
            "reason": "too few logged requests to judge drift; drift metrics removed",
        }
    result = detect_drift(
        reference,
        current,
        p_value_threshold=float(settings["p_value_threshold"]),
        drift_share_threshold=float(settings["drift_share_threshold"]),
    )
    # Recall needs a larger sample than drift: with ~500 requests (~130 churners) sampling noise alone
    # moves recall by more than the 0.05 rollback threshold.
    performance_rows = _window(
        prediction_log, model_name, list(reference.columns), int(settings["performance_window_rows"])
    )
    performance, performance_note = labeled_performance(
        performance_rows,
        ground_truth if ground_truth is not None else pd.DataFrame(),
        model_name,
        int(settings["performance_min_rows"]),
    )
    write_html_report(result, report_path, simulated=False)
    write_prometheus_metrics(result, metrics_path, simulated=False, performance=performance)
    outcome = {
        "status": "ok",
        "rows": len(current),
        "drift_share": round(result.data_drift_share, 4),
        "drift_detected": bool(result.data_drift_detected),
        "drifted_features": [item.name for item in result.feature_results if item.drifted],
        "labeled_rows": performance.sample_count if performance else 0,
        "recall": None if performance is None or performance.recall is None else round(performance.recall, 4),
        "auc": None if performance is None or performance.auc is None else round(performance.auc, 4),
    }
    if performance_note:
        outcome["performance_note"] = performance_note
    return outcome


def training_reference(usecase: str, config: Mapping[str, object]) -> pd.DataFrame:
    """The training split's feature columns, recomputed exactly as training does (same seed)."""
    data = importlib.import_module(f"usecases.{usecase}.data")
    features = importlib.import_module(f"usecases.{usecase}.schema").FEATURE_COLUMNS
    X_train, _, _, _ = data.split_data(data.load_data(config), config)
    return X_train[list(features)]


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Observed feature drift from the API's prediction log")
    parser.add_argument("usecase", nargs="?", default="churn")
    parser.add_argument("--prediction-log", default=os.getenv("PREDICTION_LOG_PATH") or DEFAULT_LOG)
    parser.add_argument("--metrics", default=os.getenv("DRIFT_METRICS_PATH") or DEFAULT_METRICS)
    parser.add_argument("--report-dir", default=DEFAULT_REPORT_DIR)
    args = parser.parse_args(argv)

    config = load_config(args.usecase)
    log_path = resolve_path(args.prediction_log)
    prediction_log = read_prediction_log(log_path) if log_path.exists() else pd.DataFrame()
    outcome = observe(
        training_reference(args.usecase, config),
        prediction_log,
        config,
        resolve_path(args.metrics),
        resolve_path(args.report_dir) / f"observed_{args.usecase}.html",
        ground_truth=read_ground_truth(log_path.with_name(GROUND_TRUTH_FILE)),
    )
    print(json.dumps(outcome, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
