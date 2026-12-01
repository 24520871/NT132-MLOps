"""Quality gate: decide whether a candidate model may become production. Pure logic, no MLflow.

Gate settings come from `gate:` in each use case's config.yaml and work for any logged metric:
- `min_<metric>`: candidate must be >= value (e.g. min_auc, min_recall, min_precision_at_k)
- `max_<metric>`: candidate must be <= value (e.g. max_rmse, max_mae)
- `max_<metric>_drop_vs_production`: higher-is-better metric may fall at most this much below production
- `max_<metric>_rise_vs_production`: lower-is-better metric may rise at most this much above production
"""
import math
import re
from dataclasses import dataclass, field
from numbers import Real

# Metrics that are proportions; their values and thresholds must lie in [0, 1].
UNIT_METRICS = {
    "auc",
    "pr_auc",
    "precision",
    "recall",
    "f1",
    "precision_at_k",
    "recall_at_k",
    "ndcg_at_k",
    "hit_rate_at_k",
    "catalog_coverage",
}

_COMPARE = re.compile(r"^max_(?P<metric>.+)_(?P<direction>drop|rise)_vs_production$")
_BOUND = re.compile(r"^(?P<kind>min|max)_(?P<metric>.+)$")


@dataclass
class GateDecision:
    accepted: bool
    reasons: list[str] = field(default_factory=list)  # why it failed, or why it passed

    def summary(self) -> str:
        return ("ACCEPTED: " if self.accepted else "REJECTED: ") + "; ".join(self.reasons)


@dataclass(frozen=True)
class GateRules:
    bounds: list[tuple[str, str, str]]       # (setting key, "min"/"max", metric)
    comparisons: list[tuple[str, str, str]]  # (setting key, "drop"/"rise", metric)
    unknown: list[str]

    @property
    def candidate_metrics(self) -> tuple[str, ...]:
        names = [m for _, _, m in self.bounds] + [m for _, _, m in self.comparisons]
        return tuple(dict.fromkeys(names))

    @property
    def production_metrics(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(m for _, _, m in self.comparisons))


def parse_gate(gate_cfg: dict) -> GateRules:
    bounds, comparisons, unknown = [], [], []
    for key in gate_cfg:
        if m := _COMPARE.match(key):
            comparisons.append((key, m["direction"], m["metric"]))
        elif m := _BOUND.match(key):
            bounds.append((key, m["kind"], m["metric"]))
        else:
            unknown.append(key)
    return GateRules(bounds, comparisons, unknown)


def required_metrics(gate_cfg: dict) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(metrics the candidate must have, metrics the production baseline must have)."""
    rules = parse_gate(gate_cfg)
    return rules.candidate_metrics, rules.production_metrics


def _number(value) -> float | None:
    if not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(value):
        return None
    return float(value)


def _in_unit(metric: str, value: float) -> bool:
    return metric not in UNIT_METRICS or 0.0 <= value <= 1.0


def evaluate_gate(
    candidate: dict[str, float],
    gate_cfg: dict,
    production: dict[str, float] | None = None,
) -> GateDecision:
    """Check every configured Gate 1 threshold and, when a production model exists, compare with it."""
    rules = parse_gate(gate_cfg)
    failures: list[str] = [f"unknown Gate 1 setting '{key}'" for key in rules.unknown]
    if not rules.bounds:
        failures.append("Gate 1 has no min_/max_ metric thresholds configured")

    values: dict[str, float] = {}
    for name in rules.candidate_metrics:
        value = _number(candidate.get(name))
        if value is None:
            failures.append(f"candidate metric '{name}' is missing or invalid")
        else:
            values[name] = value

    settings: dict[str, float] = {}
    for key, _, metric in rules.bounds + rules.comparisons:
        value = _number(gate_cfg.get(key))
        if value is None:
            failures.append(f"Gate 1 threshold '{key}' is missing or invalid")
        else:
            settings[key] = value

    if failures:
        return GateDecision(False, failures)

    for name, value in values.items():
        if not _in_unit(name, value):
            failures.append(f"candidate metric '{name}' must be between 0 and 1, got {value}")
    for key, _, metric in rules.bounds:
        if not _in_unit(metric, settings[key]):
            failures.append(f"Gate 1 threshold '{key}' must be between 0 and 1, got {settings[key]}")
    for key, _, metric in rules.comparisons:
        if settings[key] < 0 or not _in_unit(metric, settings[key]):
            limit = "between 0 and 1" if metric in UNIT_METRICS else "zero or greater"
            failures.append(f"Gate 1 threshold '{key}' must be {limit}")
    if failures:
        return GateDecision(False, failures)

    for key, kind, metric in rules.bounds:
        value, limit = values[metric], settings[key]
        if kind == "min" and value < limit:
            failures.append(f"{metric} {value:.4f} < {key} {limit}")
        if kind == "max" and value > limit:
            failures.append(f"{metric} {value:.4f} > {key} {limit}")

    if production is not None:
        if not rules.comparisons:
            failures.append("Gate 1 has no *_vs_production comparison configured")
        for key, direction, metric in rules.comparisons:
            prod = _number(production.get(metric))
            if prod is None:
                failures.append(f"production metric '{metric}' is missing or invalid")
                continue
            if not _in_unit(metric, prod):
                failures.append(f"production metric '{metric}' must be between 0 and 1, got {prod}")
                continue
            value, tolerance = values[metric], settings[key]
            if direction == "drop" and value < prod - tolerance:
                failures.append(f"{metric} {value:.4f} worse than production {prod:.4f}")
            if direction == "rise" and value > prod + tolerance:
                failures.append(f"{metric} {value:.4f} worse than production {prod:.4f}")

    if failures:
        return GateDecision(False, failures)
    note = "meets thresholds" + (
        " and is not worse than production" if production else "; no production model yet"
    )
    return GateDecision(True, [note])
