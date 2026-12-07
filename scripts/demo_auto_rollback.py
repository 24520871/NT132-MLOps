"""Demo of automatic rollback: replay the real held-out Telco split in time slices.

Uses a throw-away MLflow store (nothing in your mlflow.db is touched). Flow:
  v1 (logreg) is production -> v2 (XGBoost) is promoted (tag promoted_at, v1 = previous_production)
  -> slices 1-2 behave like the gate-time data -> from slice 3 the replayed data is degraded
  (SIMULATED: 40 % of churners are relabeled as stayers, i.e. delayed ground truth shows a worse world)
  -> recall of v2 is measured on each slice -> evaluate_rollback decides -> rollback to v1.
Recall is computed for real on the replayed rows; the degradation, API error rate and latency are simulated
and fixed healthy, so the result is a demonstration of the mechanism, not a real production result.

Run:  python -m scripts.demo_auto_rollback
"""
import os
import tempfile
from datetime import UTC, datetime

import numpy as np

SLICES, DEGRADED_FROM, SEED = 5, 3, 7


def main() -> None:
    tmp = tempfile.mkdtemp(prefix="demo_rollback_")
    os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{tmp.replace(chr(92), '/')}/mlflow.db"

    import mlflow
    from sklearn.metrics import recall_score

    from mlops.config import load_config
    from mlops.monitoring.auto_rollback import RollbackSignals, run
    from mlops.registry.promote import PREVIOUS, PRODUCTION, PROMOTED_AT_TAG, _client
    from usecases.churn.data import load_data, split_data
    from usecases.churn.model import build_models

    cfg = load_config("churn")
    X_train, X_test, y_train, y_test = split_data(load_data(cfg), cfg)
    models = build_models(cfg, y_train)
    for m in models.values():
        m.fit(X_train, y_train)
    gate_recall = float(recall_score(y_test, models["xgboost"].predict(X_test)))
    print(f"v2 (xgboost) gate-time recall on the clean hold-out: {gate_recall:.3f}")

    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    client = _client()
    client.create_registered_model("churn")
    versions = {}
    for number, name in (("1", "logreg"), ("2", "xgboost")):
        with mlflow.start_run(run_name=name) as active:
            mlflow.log_metric("recall", float(recall_score(y_test, models[name].predict(X_test))))
        mv = client.create_model_version("churn", f"runs:/{active.info.run_id}/model", active.info.run_id)
        versions[number] = mv.version
    client.set_registered_model_alias("churn", PRODUCTION, versions["1"])
    # a normal promotion of v2: previous_production = v1, production = v2, window starts now
    client.set_registered_model_alias("churn", PREVIOUS, versions["1"])
    client.set_registered_model_alias("churn", PRODUCTION, versions["2"])
    client.set_model_version_tag("churn", versions["2"], PROMOTED_AT_TAG, datetime.now(UTC).isoformat())
    print(f"promoted v2; production=v2, previous_production=v1\n")

    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(X_test))
    for i, idx in enumerate(np.array_split(order, SLICES), start=1):
        Xs, ys = X_test.iloc[idx], y_test.iloc[idx].to_numpy().copy()
        if i >= DEGRADED_FROM:  # simulated degradation
            churners = np.flatnonzero(ys == 1)
            ys[rng.choice(churners, int(0.4 * len(churners)), replace=False)] = 0
        recall = float(recall_score(ys, models["xgboost"].predict(Xs)))
        production = client.get_model_version_by_alias("churn", PRODUCTION)
        signals = RollbackSignals(
            served_version=str(production.version),
            production_version=str(production.version),
            promoted_at=datetime.fromisoformat(client.get_model_version("churn", production.version).tags[PROMOTED_AT_TAG]),
            now=datetime.now(UTC),
            request_count=500, error_rate=0.002, p95_seconds=0.05,  # simulated healthy API
            drift_simulated=0.0, current_recall=recall, baseline_recall=gate_recall,
        )
        outcome = run(cfg, signals)
        print(f"slice {i}: recall={recall:.3f}  production=v{production.version}  -> {outcome['action']}: {outcome['reason']}")
        if outcome["action"] == "rolled_back":
            now_prod = client.get_model_version_by_alias("churn", PRODUCTION).version
            tags = client.get_model_version("churn", outcome["failed_version"]).tags
            print(f"\nproduction is now v{now_prod}; v{outcome['failed_version']} tagged rolled_back={tags['rolled_back']}")
            print("In the real stack the monitoring_dag now calls POST /admin/reload so the API serves it.")
            return
    print("\nNo rollback happened (unexpected for this demo).")


if __name__ == "__main__":
    main()
