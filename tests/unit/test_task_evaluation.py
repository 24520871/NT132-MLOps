"""Task-level evaluation used by the training runner for every use case."""
import numpy as np
import pandas as pd
import pytest

from mlops.training.evaluate import (
    evaluate_model,
    evaluate_ranking,
    evaluate_regressor,
    relevant_items,
    selection_of,
    task_of,
)
from mlops.training.staging_check import evaluate_gate2


def test_regressor_metrics_on_known_values():
    m = evaluate_regressor([10, 20, 0], [12, 20, 0])
    assert m["mae"] == pytest.approx(2 / 3)
    assert m["rmse"] == pytest.approx(np.sqrt(4 / 3))
    # sMAPE: 2*2/(10+12)=0.1818, 0, 0 (both zero) -> mean*100
    assert m["smape"] == pytest.approx(100 * (4 / 22) / 3)


def test_ranking_metrics_on_known_lists():
    recs = {1: ["a", "b", "c"], 2: ["x", "y", "z"]}
    relevant = {1: {"a", "c"}, 2: {"q"}, 3: set()}
    m = evaluate_ranking(recs, relevant, k=3, n_catalog=10)
    assert m["precision_at_k"] == pytest.approx((2 / 3 + 0) / 2)
    assert m["recall_at_k"] == pytest.approx((1 + 0) / 2)
    assert m["hit_rate_at_k"] == pytest.approx(0.5)
    assert m["n_eval_users"] == 2
    assert m["catalog_coverage"] == pytest.approx(0.6)
    ideal = 1 + 1 / np.log2(3)
    assert m["ndcg_at_k"] == pytest.approx(((1 + 1 / np.log2(4)) / ideal) / 2)


def test_ranking_without_relevant_items_raises():
    with pytest.raises(ValueError):
        evaluate_ranking({}, {1: set()}, k=5)


def test_relevant_items_uses_rating_threshold():
    X = pd.DataFrame({"u": [1, 1, 2], "i": [10, 11, 10]})
    assert relevant_items(X, [4.5, 3.0, 4.0], "u", "i", 4.0) == {1: {10}, 2: {10}}


def test_task_and_selection_defaults_and_overrides():
    assert task_of({}) == "classification"
    assert selection_of({"task": "regression"}) == ("rmse", "min")
    assert selection_of({"task": "classification", "selection": {"metric": "pr_auc"}}) == ("pr_auc", "max")
    with pytest.raises(ValueError):
        task_of({"task": "clustering"})


class ConstantRegressor:
    def __init__(self, value):
        self.value = value

    def predict(self, X):
        return np.full(len(X), self.value, dtype=float)


def test_evaluate_model_regression():
    X = pd.DataFrame({"f": [1, 2, 3]})
    ev = evaluate_model({"task": "regression"}, ConstantRegressor(2.0), X, [1.0, 2.0, 3.0])
    assert ev.metrics["mae"] == pytest.approx(2 / 3)
    assert list(ev.signature_output) == [2.0, 2.0, 2.0]


def test_gate2_regression_checks_predict_output():
    X = pd.DataFrame({"f": [1.0, 2.0]})
    ok = evaluate_gate2(ConstantRegressor(1.0), ConstantRegressor(2.0), X, ["f"], ["f"], ["f"], None, "regression")
    assert ok.passed and ok.observations["mean_absolute_prediction_difference"] == 1.0
    bad = evaluate_gate2(
        ConstantRegressor(float("nan")), ConstantRegressor(2.0), X, ["f"], ["f"], ["f"], None, "regression"
    )
    assert not bad.passed and "non-finite" in bad.summary()
