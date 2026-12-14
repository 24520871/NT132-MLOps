"""Manual promotion: staging -> production, then API reload. Triggered by a person, never by another DAG.

Run it after reviewing a model that `training_dag` left on the `staging` alias (MLflow tags gate / gate2 /
gate2_reasons, Grafana "Quality gate" table):  airflow dags trigger promote_dag --conf '{"usecase": "churn"}'

`mlops.registry.promote --stage promote` refuses unless Gate 1 and Gate 2 accepted that staging version and
production has not changed since Gate 2 ran. A refusal fails the task on purpose, so the person sees it in red
(unlike training_dag, where a gate rejection is a normal, skipped outcome). Rollback stays automatic (monitoring_dag).
"""
import os
import subprocess
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator


def _notify_failure(context) -> None:
    """on_failure_callback: e-mail through the ML venv's `mlops.notify` (this file imports nothing from mlops)."""
    ti = context["task_instance"]
    subprocess.run(
        [os.environ.get("MLOPS_PYTHON", "python"), "-m", "mlops.notify", f"{ti.dag_id}.{ti.task_id} failed",
         f"Run {ti.run_id}, try {ti.try_number}.\nLog: {ti.log_url}"],
        timeout=60, check=False,
    )

with DAG(
    dag_id="promote_dag",
    description="manual approval: promote the staging model to production, then reload the API",
    schedule=None,  # only by hand
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    params={"usecase": "churn"},
    default_args={"on_failure_callback": _notify_failure, "retries": 0, "execution_timeout": timedelta(minutes=10)},
    tags=["mlops", "promotion", "manual"],
) as dag:
    promote_production = BashOperator(
        task_id="promote_production",
        bash_command="$MLOPS_PYTHON -m mlops.registry.promote {{ params.usecase }} --stage promote",
        skip_on_exit_code=None,  # exit 1 (refused) and 2 (nothing on staging) fail the task
    )
    reload_api = BashOperator(
        task_id="reload_api",
        bash_command="$MLOPS_PYTHON -m mlops.serving.reload_client",
        retries=2,
        retry_delay=timedelta(seconds=30),
    )

    promote_production >> reload_api
