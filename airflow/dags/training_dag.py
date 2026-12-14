"""Training pipeline: validate -> train -> Gate 1 (staging) -> Gate 2. Promotion to production is manual.

The run ends with the new model on the `staging` alias, Gate 2 tags set on it. A person reviews it (MLflow tags,
Grafana "Quality gate" table) and promotes it with `promote_dag` (decided 2026-12-14). Automatic rollback stays.

Every step runs the platform's own CLI inside the separate `mlops-venv` of the Airflow image ($MLOPS_PYTHON),
so Airflow's dependencies never clash with scikit-learn / xgboost / mlflow. Nothing from `mlops` is imported here.

A gate rejection is a normal outcome, not a failure: the promote CLI exits 1, the task is marked *skipped*
(skip_on_exit_code=1) and so are the tasks after it; production stays untouched. Exit 2 (nothing to promote)
and any crash fail the task.

Trigger manually, optionally for another use case:  airflow dags trigger training_dag --conf '{"usecase": "churn"}'
The first model of a use case has no production baseline: Gate 2 is skipped; promote it once with
`mlops.registry.promote <usecase> --stage bootstrap`.
"""
import os
import subprocess
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator

REJECTED = 1  # a rejected gate is skipped, and all downstream tasks require all_success


def _notify_failure(context) -> None:
    """on_failure_callback: e-mail through the ML venv's `mlops.notify` (this file imports nothing from mlops)."""
    ti = context["task_instance"]
    subprocess.run(
        [os.environ.get("MLOPS_PYTHON", "python"), "-m", "mlops.notify", f"{ti.dag_id}.{ti.task_id} failed",
         f"Run {ti.run_id}, try {ti.try_number}.\nLog: {ti.log_url}"],
        timeout=60, check=False,
    )

with DAG(
    dag_id="training_dag",
    description="validate -> train -> Gate 1 (staging) -> Gate 2; then promote by hand with promote_dag",
    schedule=None,  # by hand, or by monitoring_dag on drift / performance decay
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    params={"usecase": "churn"},
    default_args={"on_failure_callback": _notify_failure, "retries": 0, "execution_timeout": timedelta(minutes=30)},
    tags=["mlops", "training"],
) as dag:
    validate_data = BashOperator(
        task_id="validate_data",
        bash_command="$MLOPS_PYTHON -m mlops.data.check {{ params.usecase }}",
    )
    # Trains every model, logs runs to MLflow, registers the best by AUC as `candidate`.
    train = BashOperator(
        task_id="train_evaluate",
        bash_command="$MLOPS_PYTHON -m usecases.{{ params.usecase }}.train",
    )
    gate1_staging = BashOperator(
        task_id="gate1_to_staging",
        bash_command="$MLOPS_PYTHON -m mlops.registry.promote {{ params.usecase }} --stage gate1",
        skip_on_exit_code=REJECTED,
    )
    gate2_production = BashOperator(
        task_id="gate2_check",
        bash_command="$MLOPS_PYTHON -m mlops.registry.promote {{ params.usecase }} --stage gate2",
        skip_on_exit_code=REJECTED,
    )

    validate_data >> train >> gate1_staging >> gate2_production
