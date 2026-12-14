"""Watch the production model: auto-rollback first, otherwise evaluate retraining.

compute_drift -> check_rollback -> branch:
    rolled_back -> reload_api_after_rollback (retraining waits for the next run)
    alert_only  -> alert_rollback_blocked (task fails so the problem is visible)
    none        -> evaluate_metrics -> choose_retraining_path -> trigger_training / nothing

Who reacts to what: 5xx rate, p95 latency or a recall drop inside the post-promote watch window -> rollback
(the new model is bad). Feature drift, or a recall drop after the window -> retraining (the data changed).
compute_drift writes the observed drift metrics from the API's prediction log; check_rollback still runs
when it fails (trigger_rule all_done), because error/latency rollback does not depend on drift.
"""
import json
import os
import subprocess
from datetime import datetime, timedelta

from airflow import DAG
from airflow.exceptions import AirflowFailException
from airflow.operators.bash import BashOperator
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import BranchPythonOperator, PythonOperator, get_current_context
from airflow.operators.trigger_dagrun import TriggerDagRunOperator


def _route_after_rollback_check() -> str:
    """Route on the rollback CLI's JSON outcome; anything unexpected fails the task."""
    context = get_current_context()
    output = context["ti"].xcom_pull(task_ids="check_rollback")
    try:
        action = json.loads(output)["action"] if isinstance(output, str) else None
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise ValueError("Rollback check returned invalid JSON") from exc
    routes = {
        "rolled_back": "reload_api_after_rollback",
        "alert_only": "alert_rollback_blocked",
        "none": "evaluate_metrics",
    }
    if action not in routes:
        raise ValueError(f"Rollback check returned unknown action {action!r}")
    return routes[action]


def _alert_rollback_blocked() -> None:
    output = get_current_context()["ti"].xcom_pull(task_ids="check_rollback")
    raise AirflowFailException(f"Automatic rollback is needed but could not be done: {output}")


def _choose_retraining_path() -> str:
    """Route only a positive, valid decision from the separate ML environment."""
    context = get_current_context()
    task_instance = context["ti"]
    decision_output = task_instance.xcom_pull(task_ids="evaluate_metrics")
    if not isinstance(decision_output, str):
        raise ValueError("Retraining decision task did not return JSON")
    try:
        decision = json.loads(decision_output)
    except json.JSONDecodeError as exc:
        raise ValueError("Retraining decision task returned invalid JSON") from exc
    if not isinstance(decision, dict) or not isinstance(decision.get("should_retrain"), bool):
        raise ValueError("Retraining decision JSON is missing should_retrain")
    if decision["should_retrain"]:
        dag_run_id = decision.get("dag_run_id")
        if not isinstance(dag_run_id, str) or not dag_run_id:
            raise ValueError("Positive retraining decision is missing its deterministic dag_run_id")
        task_instance.xcom_push(key="dag_run_id", value=dag_run_id)
        return "trigger_training"
    return "no_retraining_needed"



def _notify_failure(context) -> None:
    """on_failure_callback: e-mail through the ML venv's `mlops.notify` (this file imports nothing from mlops)."""
    ti = context["task_instance"]
    subprocess.run(
        [os.environ.get("MLOPS_PYTHON", "python"), "-m", "mlops.notify", f"{ti.dag_id}.{ti.task_id} failed",
         f"Run {ti.run_id}, try {ti.try_number}.\nLog: {ti.log_url}"],
        timeout=60, check=False,
    )

with DAG(
    dag_id="monitoring_dag",
    description="Evaluate real production metrics and request retraining when configured conditions are met",
    schedule="@hourly",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    default_args={"on_failure_callback": _notify_failure, "retries": 1, "retry_delay": timedelta(minutes=5)},
    tags=["mlops", "monitoring"],
) as dag:
    # The next tasks read drift from Prometheus, which scrapes node-exporter's textfile every 15 s:
    # wait two scrape intervals so they see this run's result, not the previous one.
    compute_drift = BashOperator(
        task_id="compute_drift",
        bash_command="$MLOPS_PYTHON -m mlops.monitoring.observe_drift churn && sleep ${DRIFT_SCRAPE_WAIT_SECONDS:-35}",
        retries=0,
        execution_timeout=timedelta(minutes=5),
    )
    check_rollback = BashOperator(
        task_id="check_rollback",
        bash_command="$MLOPS_PYTHON -m mlops.monitoring.auto_rollback churn",
        do_xcom_push=True,
        execution_timeout=timedelta(minutes=2),
        trigger_rule="all_done",
    )
    route_rollback = BranchPythonOperator(
        task_id="route_after_rollback_check",
        python_callable=_route_after_rollback_check,
    )
    reload_api_after_rollback = BashOperator(
        task_id="reload_api_after_rollback",
        bash_command="$MLOPS_PYTHON -m mlops.serving.reload_client",
        retries=2,
        retry_delay=timedelta(seconds=30),
    )
    alert_rollback_blocked = PythonOperator(
        task_id="alert_rollback_blocked",
        python_callable=_alert_rollback_blocked,
        retries=0,
        on_failure_callback=None,  # auto_rollback already e-mailed this case
    )
    evaluate_metrics = BashOperator(
        task_id="evaluate_metrics",
        bash_command="$MLOPS_PYTHON -m mlops.monitoring.trigger_retrain",
        do_xcom_push=True,
        execution_timeout=timedelta(minutes=2),
    )
    choose_path = BranchPythonOperator(
        task_id="choose_retraining_path",
        python_callable=_choose_retraining_path,
    )
    trigger_training = TriggerDagRunOperator(
        task_id="trigger_training",
        trigger_dag_id="training_dag",
        trigger_run_id="{{ ti.xcom_pull(task_ids='choose_retraining_path', key='dag_run_id') }}",
        conf={"usecase": "churn", "source": "stage_i_monitoring"},
        reset_dag_run=False,
        skip_when_already_exists=True,
        wait_for_completion=False,
    )
    no_retraining_needed = EmptyOperator(task_id="no_retraining_needed")

    compute_drift >> check_rollback >> route_rollback >> [reload_api_after_rollback, alert_rollback_blocked, evaluate_metrics]
    evaluate_metrics >> choose_path >> [trigger_training, no_retraining_needed]
