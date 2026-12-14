"""Run Gate 1, Gate 2, and the guarded MLflow alias promotion as separate stages."""
import argparse
import importlib
import json
import logging
import math
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from numbers import Real
from typing import Sequence

import mlflow
import mlflow.sklearn
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from mlops import notify
from mlops.config import load_config, tracking_uri
from mlops.training.evaluate import task_of
from mlops.training.quality_gate import UNIT_METRICS, GateDecision, evaluate_gate, required_metrics
from mlops.training.staging_check import evaluate_gate2

log = logging.getLogger(__name__)

CANDIDATE, STAGING, PRODUCTION, PREVIOUS = (
    "candidate",
    "staging",
    "production",
    "previous_production",
)
GATE1_TAG = "gate1"
GATE2_TAG = "gate2"
GATE_REASONS_TAG = "gate_reasons"
PROMOTED_AT_TAG = "promoted_at"
GATE2_REASONS_TAG = "gate2_reasons"
GATE2_BASELINE_TAG = "gate2_production_version"
GATE2_OBSERVATIONS_TAG = "gate2_observations"
BOOTSTRAP_TAG = "bootstrap"
BOOTSTRAP_REASONS_TAG = "bootstrap_reasons"


class NoCandidateError(RuntimeError):
    """No model version carries the `candidate` alias."""


class NoStagingError(RuntimeError):
    """No model version carries the `staging` alias."""


class RegistryOperationError(RuntimeError):
    """An MLflow operation failed or a registry compensation was incomplete."""


def _client() -> MlflowClient:
    return MlflowClient(tracking_uri())


def _version_by_alias(client: MlflowClient, model_name: str, alias: str):
    try:
        return client.get_model_version_by_alias(model_name, alias)
    except MlflowException as exc:
        missing_alias = (
            exc.error_code == "INVALID_PARAMETER_VALUE"
            and f"alias {alias} not found" in exc.message.lower()
        )
        if exc.error_code == "RESOURCE_DOES_NOT_EXIST" or missing_alias:
            return None
        raise


def _run_metrics(client: MlflowClient, run_id: str) -> dict[str, float]:
    try:
        return dict(client.get_run(run_id).data.metrics)
    except MlflowException as exc:
        raise RegistryOperationError(f"Could not read metrics for MLflow run {run_id}: {exc}") from exc


def _metric_failures(
    metrics: dict[str, float], required: tuple[str, ...], label: str
) -> list[str]:
    failures: list[str] = []
    for name in required:
        value = metrics.get(name)
        if not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(value):
            failures.append(f"{label} metric '{name}' is missing or invalid")
        elif name in UNIT_METRICS and not 0.0 <= float(value) <= 1.0:
            failures.append(f"{label} metric '{name}' must be between 0 and 1, got {value}")
    return failures


def _version_metrics(
    client: MlflowClient,
    model_version,
    required: tuple[str, ...],
    label: str,
) -> tuple[dict[str, float], list[str]]:
    if not model_version.run_id:
        return {}, [f"{label} model version v{model_version.version} has no MLflow run_id"]
    metrics = _run_metrics(client, model_version.run_id)
    return metrics, _metric_failures(metrics, required, label)


def register_candidate(model_name: str, run_id: str) -> str:
    """Register the model logged in a run and mark that version `candidate`."""
    mlflow.set_tracking_uri(tracking_uri())
    try:
        model_version = mlflow.register_model(f"runs:/{run_id}/model", model_name)
        _client().set_registered_model_alias(model_name, CANDIDATE, model_version.version)
    except MlflowException as exc:
        raise RegistryOperationError(f"Could not register candidate for '{model_name}': {exc}") from exc
    return str(model_version.version)


@dataclass(frozen=True)
class PromotionResult:
    stage: str
    decision: GateDecision
    version: str
    previous_production: str | None = None
    observations: dict[str, float] = field(default_factory=dict)


def _tag_gate1(client: MlflowClient, model_name: str, version: str, decision: GateDecision) -> None:
    status = "accepted" if decision.accepted else "rejected"
    try:
        client.set_model_version_tag(model_name, version, GATE1_TAG, status)
        # Keep the existing tag contract for dashboards and older tooling.
        client.set_model_version_tag(model_name, version, "gate", status)
        client.set_model_version_tag(model_name, version, GATE_REASONS_TAG, "; ".join(decision.reasons))
    except MlflowException as exc:
        raise RegistryOperationError(f"Could not record Gate 1 result for v{version}: {exc}") from exc


def gate1_candidate(model_name: str, gate_cfg: dict) -> PromotionResult:
    """Evaluate candidate metrics and move an accepted candidate to `staging` only."""
    client = _client()
    candidate = _version_by_alias(client, model_name, CANDIDATE)
    if candidate is None:
        staged = _version_by_alias(client, model_name, STAGING)
        if staged is not None:
            tags = client.get_model_version(model_name, staged.version).tags
            if tags.get(GATE1_TAG) == "accepted":
                production = _version_by_alias(client, model_name, PRODUCTION)
                return PromotionResult(
                    GATE1_TAG,
                    GateDecision(True, ["candidate was already accepted into staging"]),
                    str(staged.version),
                    str(production.version) if production is not None else None,
                )
        raise NoCandidateError(
            f"No '{CANDIDATE}' version of '{model_name}'. Train first with "
            f"python -m usecases.{model_name}.train."
        )

    production = _version_by_alias(client, model_name, PRODUCTION)
    candidate_required, production_required = required_metrics(gate_cfg)
    candidate_metrics, failures = _version_metrics(
        client, candidate, candidate_required, "candidate"
    )
    production_metrics: dict[str, float] | None = None
    if production is not None:
        production_metrics, production_failures = _version_metrics(
            client, production, production_required, "production"
        )
        failures.extend(production_failures)

    decision = (
        GateDecision(False, failures)
        if failures
        else evaluate_gate(candidate_metrics, gate_cfg, production_metrics)
    )
    _tag_gate1(client, model_name, str(candidate.version), decision)
    if decision.accepted:
        try:
            client.set_registered_model_alias(model_name, STAGING, candidate.version)
            client.delete_registered_model_alias(model_name, CANDIDATE)
        except MlflowException as exc:
            raise RegistryOperationError(
                f"Gate 1 accepted v{candidate.version}, but staging alias update failed: {exc}"
            ) from exc
        log.info("Gate 1 accepted %s v%s into staging", model_name, candidate.version)
    else:
        log.warning("Gate 1 rejected %s v%s: %s", model_name, candidate.version, decision.summary())
        # The verdict is kept in the version's gate1 tags; the alias goes, so `candidate` only ever names a
        # version that is still waiting for Gate 1. A cleanup failure does not change the rejection.
        try:
            client.delete_registered_model_alias(model_name, CANDIDATE)
        except MlflowException as exc:
            log.warning("Gate 1 rejected v%s but could not remove the candidate alias: %s", candidate.version, exc)
    return PromotionResult(
        GATE1_TAG,
        decision,
        str(candidate.version),
        str(production.version) if production is not None else None,
    )


def _signature_fields(model_name: str, version: str) -> list[str] | None:
    uri = f"models:/{model_name}/{version}"
    try:
        info = mlflow.models.get_model_info(uri)
    except MlflowException as exc:
        raise RegistryOperationError(f"Could not read MLflow model signature for v{version}: {exc}") from exc
    if info.signature is None:
        return None
    return [field.name for field in info.signature.inputs]


def _load_sklearn_model(model_name: str, version: str):
    uri = f"models:/{model_name}/{version}"
    try:
        return mlflow.sklearn.load_model(uri)
    except MlflowException as exc:
        raise RegistryOperationError(f"Could not load MLflow model v{version}: {exc}") from exc


def _tag_gate2(
    client: MlflowClient,
    model_name: str,
    version: str,
    decision: GateDecision,
    production_version: str | None,
    observations: dict[str, float],
) -> None:
    status = "accepted" if decision.accepted else "rejected"
    try:
        client.set_model_version_tag(model_name, version, GATE2_TAG, status)
        client.set_model_version_tag(
            model_name, version, GATE2_REASONS_TAG, "; ".join(decision.reasons)
        )
        if decision.accepted and production_version is not None:
            client.set_model_version_tag(
                model_name, version, GATE2_BASELINE_TAG, production_version
            )
            client.set_model_version_tag(
                model_name,
                version,
                GATE2_OBSERVATIONS_TAG,
                json.dumps(observations, sort_keys=True),
            )
    except MlflowException as exc:
        raise RegistryOperationError(f"Could not record Gate 2 result for v{version}: {exc}") from exc


def _usecase_modules(name: str):
    """(data module, schema module) of a use case; both follow the shared use-case interface."""
    return (
        importlib.import_module(f"usecases.{name}.data"),
        importlib.import_module(f"usecases.{name}.schema"),
    )


def gate2_staging(cfg: dict) -> PromotionResult:
    """Run objective checks on the staged model; compare and latency are informational."""
    try:
        data_module, schema_module = _usecase_modules(cfg["name"])
    except (KeyError, ImportError) as exc:
        raise RegistryOperationError(
            f"Gate 2 cannot load the use case for config {cfg.get('name')!r}: {exc}"
        ) from exc

    client = _client()
    model_name = cfg["model_name"]
    staged = _version_by_alias(client, model_name, STAGING)
    if staged is None:
        raise NoStagingError(f"No '{STAGING}' version of '{model_name}' is available for Gate 2")
    production = _version_by_alias(client, model_name, PRODUCTION)
    if production is None:
        decision = GateDecision(False, ["production baseline is required for Gate 2; no promotion made"])
        _tag_gate2(client, model_name, str(staged.version), decision, None, {})
        return PromotionResult(GATE2_TAG, decision, str(staged.version))

    observations: dict[str, float] = {}
    mlflow.set_tracking_uri(tracking_uri())
    try:
        staged_model = _load_sklearn_model(model_name, str(staged.version))
        production_model = _load_sklearn_model(model_name, str(production.version))
        staged_signature = _signature_fields(model_name, str(staged.version))
        production_signature = _signature_fields(model_name, str(production.version))
        frame = data_module.load_data(cfg)
        _, held_out, _, _ = data_module.split_data(frame, cfg)
    except (OSError, ValueError, KeyError) as exc:
        decision = GateDecision(False, [f"could not prepare Gate 2 checks: {exc}"])
    else:
        result = evaluate_gate2(
            staged_model,
            production_model,
            held_out,
            list(schema_module.FEATURE_COLUMNS),
            staged_signature,
            production_signature,
            float(cfg["threshold"]) if "threshold" in cfg else None,
            task_of(cfg),
        )
        decision = GateDecision(result.passed, result.reasons)
        observations = result.observations

    current_production = _version_by_alias(client, model_name, PRODUCTION)
    if current_production is None or str(current_production.version) != str(production.version):
        decision = GateDecision(False, ["production baseline changed during Gate 2; rerun the check"])
        observations = {}
    _tag_gate2(
        client,
        model_name,
        str(staged.version),
        decision,
        str(production.version) if decision.accepted else None,
        observations,
    )
    if decision.accepted:
        log.info(
            "Gate 2 passed for %s v%s against production v%s; observations=%s",
            model_name,
            staged.version,
            production.version,
            observations,
        )
    else:
        log.warning("Gate 2 rejected %s v%s: %s", model_name, staged.version, decision.summary())
    return PromotionResult(
        GATE2_TAG,
        decision,
        str(staged.version),
        str(production.version),
        observations,
    )


def _restore_alias(
    client: MlflowClient, model_name: str, alias: str, version: str | None
) -> None:
    if version is None:
        if _version_by_alias(client, model_name, alias) is not None:
            client.delete_registered_model_alias(model_name, alias)
    else:
        client.set_registered_model_alias(model_name, alias, version)


def promote_staging(model_name: str) -> PromotionResult:
    """Promote only a staged version with accepted Gate 1/2 and a current baseline."""
    client = _client()
    staged = _version_by_alias(client, model_name, STAGING)
    if staged is None:
        raise NoStagingError(f"No '{STAGING}' version of '{model_name}' is available to promote")
    production = _version_by_alias(client, model_name, PRODUCTION)
    tags = client.get_model_version(model_name, staged.version).tags

    if production is not None and str(staged.version) == str(production.version):
        if tags.get(GATE1_TAG) != "accepted" or tags.get(GATE2_TAG) != "accepted":
            decision = GateDecision(False, ["already-production version has no accepted Gate 1/2 tags"])
            return PromotionResult("promote", decision, str(staged.version), str(production.version))
        decision = GateDecision(True, ["staged version is already production; no alias changes made"])
        return PromotionResult("promote", decision, str(staged.version), str(production.version))
    if production is None:
        decision = GateDecision(False, ["production baseline is required; no promotion made"])
        return PromotionResult("promote", decision, str(staged.version))
    if tags.get(GATE1_TAG) != "accepted":
        decision = GateDecision(False, ["staged version has no accepted Gate 1 result"])
        return PromotionResult("promote", decision, str(staged.version), str(production.version))
    if tags.get(GATE2_TAG) != "accepted":
        decision = GateDecision(False, ["staged version has no accepted Gate 2 result"])
        return PromotionResult("promote", decision, str(staged.version), str(production.version))
    if tags.get(GATE2_BASELINE_TAG) != str(production.version):
        decision = GateDecision(False, ["Gate 2 baseline is stale; rerun Gate 2 before promotion"])
        return PromotionResult("promote", decision, str(staged.version), str(production.version))

    previous = _version_by_alias(client, model_name, PREVIOUS)
    previous_version = str(previous.version) if previous is not None else None
    try:
        client.set_registered_model_alias(model_name, PREVIOUS, production.version)
        client.set_registered_model_alias(model_name, PRODUCTION, staged.version)
    except MlflowException as operation_error:
        cleanup_errors: list[str] = []
        for alias, version in ((PRODUCTION, str(production.version)), (PREVIOUS, previous_version)):
            try:
                _restore_alias(client, model_name, alias, version)
            except MlflowException as cleanup_error:
                cleanup_errors.append(f"could not restore alias '{alias}': {cleanup_error}")
        detail = f"MLflow alias promotion failed for '{model_name}' v{staged.version}: {operation_error}"
        if cleanup_errors:
            detail += "; registry compensation incomplete: " + "; ".join(cleanup_errors)
        raise RegistryOperationError(detail) from operation_error

    # Start of the post-promote watch window used by monitoring.auto_rollback. A failure here must not
    # undo a successful promotion; without the tag, auto-rollback simply stays inactive for this version.
    try:
        client.set_model_version_tag(
            model_name, staged.version, PROMOTED_AT_TAG, datetime.now(UTC).isoformat()
        )
    except MlflowException as tag_error:
        log.warning("Promoted v%s but could not record %s: %s", staged.version, PROMOTED_AT_TAG, tag_error)
    # The version left staging; `staging` names only a version waiting for Gate 2 / promotion.
    # (A Gate 2 rejection keeps the alias: `--stage bootstrap` of a new use case needs it.)
    try:
        client.delete_registered_model_alias(model_name, STAGING)
    except MlflowException as alias_error:
        log.warning("Promoted v%s but could not remove the staging alias: %s", staged.version, alias_error)

    decision = GateDecision(True, ["Gate 1 and Gate 2 passed; production alias updated"])
    log.info(
        "Promoted %s v%s to production; previous_production=v%s",
        model_name,
        staged.version,
        production.version,
    )
    return PromotionResult("promote", decision, str(staged.version), str(production.version))


def bootstrap_production(cfg: dict) -> PromotionResult:
    """Make the first production version of a use case that has none (explicit, opt-in).

    Gate 2 needs a production baseline, so a new use case cannot reach production through it.
    This stage only runs when no `production` alias exists, requires an accepted Gate 1 on the
    staged version, and applies the Gate 2 objective checks (signature, load, valid predictions on
    the held-out split) to that model alone. The version is tagged `bootstrap=first_production`.
    Every later model goes through the normal gate1 -> gate2 -> promote flow.
    """
    client = _client()
    model_name = cfg["model_name"]
    production = _version_by_alias(client, model_name, PRODUCTION)
    if production is not None:
        decision = GateDecision(
            False, [f"production v{production.version} already exists; use gate2 and promote instead"]
        )
        return PromotionResult("bootstrap", decision, str(production.version), str(production.version))
    staged = _version_by_alias(client, model_name, STAGING)
    if staged is None:
        raise NoStagingError(
            f"No '{STAGING}' version of '{model_name}'; run --stage gate1 after training first"
        )
    version = str(staged.version)
    if client.get_model_version(model_name, version).tags.get(GATE1_TAG) != "accepted":
        decision = GateDecision(False, ["staged version has no accepted Gate 1 result"])
        return PromotionResult("bootstrap", decision, version)

    try:
        data_module, schema_module = _usecase_modules(cfg["name"])
        mlflow.set_tracking_uri(tracking_uri())
        model = _load_sklearn_model(model_name, version)
        signature = _signature_fields(model_name, version)
        frame = data_module.load_data(cfg)
        _, held_out, _, _ = data_module.split_data(frame, cfg)
    except (OSError, ValueError, KeyError, ImportError) as exc:
        decision, observations = GateDecision(False, [f"could not prepare bootstrap checks: {exc}"]), {}
    else:
        result = evaluate_gate2(
            model,
            model,
            held_out,
            list(schema_module.FEATURE_COLUMNS),
            signature,
            signature,
            float(cfg["threshold"]) if "threshold" in cfg else None,
            task_of(cfg),
        )
        decision = GateDecision(result.passed, result.reasons)
        observations = result.observations

    if _version_by_alias(client, model_name, PRODUCTION) is not None:
        decision = GateDecision(False, ["a production version appeared during bootstrap; nothing changed"])
    try:
        client.set_model_version_tag(
            model_name, version, BOOTSTRAP_REASONS_TAG, "; ".join(decision.reasons)
        )
        if decision.accepted:
            client.set_registered_model_alias(model_name, PRODUCTION, version)
            client.set_model_version_tag(model_name, version, BOOTSTRAP_TAG, "first_production")
            client.delete_registered_model_alias(model_name, STAGING)
    except MlflowException as exc:
        raise RegistryOperationError(f"Bootstrap of '{model_name}' v{version} failed: {exc}") from exc
    if decision.accepted:
        log.info("Bootstrapped %s v%s as the first production model", model_name, version)
    else:
        log.warning("Bootstrap rejected %s v%s: %s", model_name, version, decision.summary())
    return PromotionResult("bootstrap", decision, version, None, observations)


def _run_stage(usecase: str, stage: str) -> PromotionResult:
    cfg = load_config(usecase)
    if stage == "gate1":
        return gate1_candidate(cfg["model_name"], cfg["gate"])
    if stage == "gate2":
        return gate2_staging(cfg)
    if stage == "bootstrap":
        return bootstrap_production(cfg)
    return promote_staging(cfg["model_name"])



def _notify_result(usecase: str, stage: str, result: PromotionResult) -> None:
    """E-mail the outcomes a person acts on. Gate 1 accepted is silent: the Gate 2 e-mail follows."""
    v = f"{usecase} v{result.version}"
    reasons = "\n".join(f"- {r}" for r in result.decision.reasons)
    accepted = result.decision.accepted
    if stage == "gate1" and not accepted:
        notify.send(f"{v} rejected by Gate 1", f"Production is unchanged.\n\nReasons:\n{reasons}")
    elif stage == "gate2" and accepted:
        notify.send(
            f"{v} is waiting for approval",
            f"{v} passed Gate 1 and Gate 2 and is on the 'staging' alias. Production is unchanged.\n\n"
            f"Gate 2:\n{reasons}\n\nReview it in MLflow (compare with production), then in Airflow trigger "
            f'promote_dag with {{"usecase": "{usecase}"}} to serve it.',
        )
    elif stage == "gate2":
        notify.send(f"{v} rejected by Gate 2", f"Production is unchanged.\n\nReasons:\n{reasons}")
    elif stage in ("promote", "bootstrap") and accepted:
        before = f" (previous: v{result.previous_production})" if result.previous_production else ""
        notify.send(f"{v} is now in production", f"{v} was promoted{before}; the API reloads it.\n\n{reasons}")
    elif stage in ("promote", "bootstrap"):
        notify.send(f"{v} promotion refused", f"Production is unchanged.\n\nReasons:\n{reasons}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a model quality gate or guarded promotion")
    parser.add_argument("usecase", help="e.g. churn")
    parser.add_argument(
        "--stage",
        choices=("gate1", "gate2", "promote", "bootstrap"),
        default="promote",
        help="gate1 evaluates candidate into staging; gate2 validates staging; promote updates aliases; "
        "bootstrap makes the first production version of a use case that has none",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        result = _run_stage(args.usecase, args.stage)
    except (NoCandidateError, NoStagingError) as exc:
        log.error("%s", exc)
        return 2
    except (RegistryOperationError, MlflowException, KeyError, OSError, ValueError) as exc:
        log.exception("Stage '%s' could not complete", args.stage)
        print(str(exc))
        return 2

    print(f"{args.stage} v{result.version}: {result.decision.summary()}")
    _notify_result(args.usecase, args.stage, result)
    if result.observations:
        print(f"informational observations: {json.dumps(result.observations, sort_keys=True)}")
    return 0 if result.decision.accepted else 1


if __name__ == "__main__":
    sys.exit(main())
