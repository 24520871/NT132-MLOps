"""Airflow DAG import and pre-training validation dependency checks."""
from pathlib import Path

import pytest


def test_training_dag_validation_blocks_downstream_tasks():
    try:
        from airflow.models import DagBag
    except (ImportError, ModuleNotFoundError):
        pytest.skip("full Airflow installation is required for DAG import validation")

    dag_folder = Path(__file__).resolve().parents[2] / "airflow" / "dags"
    dag_bag = DagBag(dag_folder=str(dag_folder), include_examples=False)

    assert not dag_bag.import_errors
    dag = dag_bag.get_dag("training_dag")
    assert dag is not None
    validate = dag.get_task("validate_data")
    train = dag.get_task("train_evaluate")
    gate1 = dag.get_task("gate1_to_staging")
    gate2 = dag.get_task("gate2_check")

    assert "train_evaluate" in validate.downstream_task_ids
    assert train.trigger_rule == "all_success"
    assert "gate1_to_staging" in train.downstream_task_ids
    assert gate1.trigger_rule == gate2.trigger_rule == "all_success"
    assert "gate2_check" in gate1.downstream_task_ids
    # promotion is manual (promote_dag): training ends at Gate 2 and never touches production
    assert not gate2.downstream_task_ids
    assert {t.task_id for t in dag.tasks} == {"validate_data", "train_evaluate", "gate1_to_staging", "gate2_check"}
    # Airflow 2.10 stores skip_on_exit_code as a list, older versions as the int that was passed in
    skip_codes = [[t.skip_on_exit_code] if isinstance(t.skip_on_exit_code, int) else list(t.skip_on_exit_code)
                  for t in (gate1, gate2)]
    assert skip_codes == [[1], [1]]


def test_promote_dag_is_manual_and_fails_loudly():
    try:
        from airflow.models import DagBag
    except (ImportError, ModuleNotFoundError):
        pytest.skip("full Airflow installation is required for DAG import validation")

    dag_folder = Path(__file__).resolve().parents[2] / "airflow" / "dags"
    dag = DagBag(dag_folder=str(dag_folder), include_examples=False).get_dag("promote_dag")
    assert dag is not None
    assert dag.schedule_interval is None  # never on a timer
    promote = dag.get_task("promote_production")
    assert "--stage promote" in promote.bash_command
    # a refused promotion must be red for the person who clicked, not silently skipped
    codes = promote.skip_on_exit_code
    codes = [codes] if isinstance(codes, int) else list(codes or [])
    assert 1 not in codes and 2 not in codes
    assert "reload_api" in promote.downstream_task_ids
    # every failed task e-mails a person (mlops.notify); training and monitoring share it
    for dag_id in ("promote_dag", "training_dag", "monitoring_dag"):
        d = DagBag(dag_folder=str(dag_folder), include_examples=False).get_dag(dag_id)
        assert d.default_args.get("on_failure_callback") is not None, dag_id


def test_monitoring_dag_computes_drift_before_the_rollback_check():
    try:
        from airflow.models import DagBag
    except (ImportError, ModuleNotFoundError):
        pytest.skip("full Airflow installation is required for DAG import validation")

    dag_folder = Path(__file__).resolve().parents[2] / "airflow" / "dags"
    dag = DagBag(dag_folder=str(dag_folder), include_examples=False).get_dag("monitoring_dag")
    assert dag is not None
    drift = dag.get_task("compute_drift")
    check = dag.get_task("check_rollback")
    assert "observe_drift" in drift.bash_command
    assert drift.downstream_task_ids == {"check_rollback"}
    assert check.trigger_rule == "all_done"  # error/latency rollback must not depend on the drift job
