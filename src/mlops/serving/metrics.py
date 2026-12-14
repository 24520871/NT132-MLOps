"""Prometheus metrics for the API (Stage H). Names follow the contract in docs/TASKS_DASHBOARD.md.

Each Metrics instance owns its own registry, so create_app() can be called many times (tests)
without "duplicated timeseries" errors. Drift / recall / AUC gauges are NOT here: they come from
the drift script via the node-exporter textfile collector.
"""
from dataclasses import dataclass

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

PROB_BUCKETS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
# regression outputs (forecast: units sold per day, mean ~56, max ~230 in the training data)
VALUE_BUCKETS = (10, 20, 30, 40, 50, 60, 70, 80, 100, 125, 150, 200, 250)


@dataclass(frozen=True)
class Observation:
    """What one prediction adds to the per-use-case metrics; returned by an adapter's `summarize(resp)`.

    label: outcome class shown in Grafana (e.g. "fraud", "cold_start"); probability: classifiers only;
    values: numeric outputs of a regression model (one per forecast day).
    """

    label: str
    probability: float | None = None
    values: tuple[float, ...] = ()
UNMATCHED = "unmatched"  # endpoint label for 404s: keeps label cardinality bounded


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "api_requests_total", "HTTP requests handled", ["endpoint", "status"], registry=self.registry
        )
        self.duration = Histogram(
            "api_request_duration_seconds", "HTTP request latency", ["endpoint"], registry=self.registry
        )
        self.predictions = Counter(
            "churn_predictions_total", "Churn predictions served", ["label"], registry=self.registry
        )
        self.probability = Histogram(
            "churn_probability", "Predicted churn probability", buckets=PROB_BUCKETS, registry=self.registry
        )
        # per-use-case metrics for the Grafana use-case selector (churn_* above stay for the churn-only panels)
        self.usecase_predictions = Counter(
            "predictions_total", "Predictions served, per use case and outcome label", ["usecase", "label"],
            registry=self.registry,
        )
        self.usecase_probability = Histogram(
            "prediction_probability", "Predicted probability of the positive class (classifiers)", ["usecase"],
            buckets=PROB_BUCKETS, registry=self.registry,
        )
        self.usecase_value = Histogram(
            "prediction_value", "Predicted value (regression models, e.g. units sold per day)", ["usecase"],
            buckets=VALUE_BUCKETS, registry=self.registry,
        )
        self.model_info = Gauge(
            "model_version_info", "1 for the model version currently served", ["model", "version"],
            registry=self.registry,
        )
        self._served: dict[str, str] = {}  # model name -> version currently served

    def observe_request(self, endpoint: str, status: int, seconds: float) -> None:
        self.requests.labels(endpoint=endpoint, status=str(status)).inc()
        self.duration.labels(endpoint=endpoint).observe(seconds)

    def observe_prediction(self, label: str, probability: float) -> None:
        self.predictions.labels(label=label).inc()
        self.probability.observe(probability)

    def observe_usecase(self, usecase: str, obs: Observation) -> None:
        self.usecase_predictions.labels(usecase=usecase, label=obs.label).inc()
        if obs.probability is not None:
            self.usecase_probability.labels(usecase=usecase).observe(obs.probability)
        for v in obs.values:
            self.usecase_value.labels(usecase=usecase).observe(v)

    def set_model(self, model: str, version: str) -> None:
        """Mark `version` as the served one for `model` and drop that model's previous version series."""
        previous = self._served.get(model)
        if previous == version:
            return
        if previous is not None:
            self.model_info.remove(model, previous)
        self.model_info.labels(model=model, version=version).set(1)
        self._served[model] = version

    def render(self) -> bytes:
        return generate_latest(self.registry)
