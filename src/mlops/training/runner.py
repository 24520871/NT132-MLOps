"""Generic training loop: fit each model, evaluate, log to MLflow, register the best as candidate."""
import logging
from dataclasses import dataclass

import mlflow
from mlflow.models import infer_signature
from sklearn.base import BaseEstimator

from mlops.config import artifact_root, tracking_uri
from mlops.registry.promote import register_candidate
from mlops.training.evaluate import evaluate_model, selection_of, task_of

log = logging.getLogger(__name__)


@dataclass
class TrainingResult:
    best_model: str
    run_id: str
    version: str
    metrics: dict[str, float]
    all_metrics: dict[str, dict[str, float]]


def run_training(
    cfg: dict,
    models: dict[str, BaseEstimator],
    X_train,
    X_test,
    y_train,
    y_test,
    data_sha256: str = "",
) -> TrainingResult:
    """Train all models, log each as an MLflow run, register the best as `candidate`.

    Evaluation follows cfg['task'] (classification / regression / ranking); the best model is chosen
    by cfg['selection'] (default: AUC for classification, RMSE for regression, precision@k for ranking).
    """
    task = task_of(cfg)
    select_metric, select_mode = selection_of(cfg)
    mlflow.set_tracking_uri(tracking_uri())
    if mlflow.get_experiment_by_name(cfg["experiment"]) is None:
        mlflow.create_experiment(cfg["experiment"], artifact_location=artifact_root())
    mlflow.set_experiment(cfg["experiment"])

    runs: dict[str, tuple[str, dict[str, float]]] = {}
    for name, pipe in models.items():
        with mlflow.start_run(run_name=name) as run:
            pipe.fit(X_train, y_train)
            evaluation = evaluate_model(cfg, pipe, X_test, y_test)
            metrics = evaluation.metrics
            if select_metric not in metrics:
                raise ValueError(f"selection metric '{select_metric}' was not computed for task '{task}'")

            mlflow.set_tags({"usecase": cfg["name"], "model_type": name, "task": task})
            params = {
                **{f"{name}.{k}": v for k, v in cfg["models"][name].items()},
                **cfg["split"],
                "n_train": len(X_train),
                "n_test": len(X_test),
                "data_sha256": data_sha256,
                "selection_metric": select_metric,
            }
            if "threshold" in cfg:
                params["threshold"] = cfg["threshold"]
            if "ranking" in cfg:
                params.update({f"ranking.{k}": v for k, v in cfg["ranking"].items()})
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            for artifact_name, content in evaluation.artifacts.items():
                mlflow.log_dict(content, artifact_name)
            mlflow.sklearn.log_model(
                pipe,
                name="model",
                signature=infer_signature(X_test, evaluation.signature_output),
                input_example=X_test.head(3),
                # skops (the default) rejects numpy/xgboost types in our pipelines; our own store is trusted
                serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
            )
            runs[name] = (run.info.run_id, metrics)
            log.info("%s: %s", name, {k: round(v, 4) for k, v in metrics.items()})

    pick = max if select_mode == "max" else min
    best = pick(runs, key=lambda n: runs[n][1][select_metric])
    run_id, metrics = runs[best]
    with mlflow.start_run(run_id=run_id):
        mlflow.set_tag("selected", "true")
    version = register_candidate(cfg["model_name"], run_id)
    return TrainingResult(best, run_id, version, metrics, {n: m for n, (_, m) in runs.items()})


def train_usecase(usecase: str) -> TrainingResult:
    """Shared `python -m usecases.<name>.train` body: load -> split -> build models -> run_training.

    Uses the use-case interface: data.load_data(cfg), data.split_data(df, cfg),
    model.build_models(cfg, y_train).
    """
    import importlib

    from mlops.config import load_config
    from mlops.data.ingest import file_sha256, locate

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    data = importlib.import_module(f"usecases.{usecase}.data")
    model = importlib.import_module(f"usecases.{usecase}.model")
    cfg = load_config(usecase)
    df = data.load_data(cfg)
    X_train, X_test, y_train, y_test = data.split_data(df, cfg)
    result = run_training(
        cfg,
        model.build_models(cfg, y_train),
        X_train,
        X_test,
        y_train,
        y_test,
        data_sha256=file_sha256(locate(cfg["data"])),
    )
    m = {k: round(v, 4) for k, v in result.metrics.items()}
    print(f"best={result.best_model} registered '{cfg['model_name']}' v{result.version} as candidate {m}")
    print(f"run_id={result.run_id}")
    return result
