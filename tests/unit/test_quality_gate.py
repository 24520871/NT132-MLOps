from mlops.training.quality_gate import evaluate_gate

GATE = {"min_auc": 0.80, "min_recall": 0.60, "max_auc_drop_vs_production": 0.0}


def test_accepts_when_thresholds_met_and_no_production():
    d = evaluate_gate({"auc": 0.84, "recall": 0.70}, GATE)
    assert d.accepted and "no production" in d.summary()


def test_rejects_low_auc():
    d = evaluate_gate({"auc": 0.75, "recall": 0.90}, GATE)
    assert not d.accepted and "auc" in d.summary()


def test_rejects_low_recall():
    d = evaluate_gate({"auc": 0.90, "recall": 0.50}, GATE)
    assert not d.accepted and "recall" in d.summary()


def test_reports_every_failure():
    d = evaluate_gate({"auc": 0.5, "recall": 0.1}, GATE)
    assert len(d.reasons) == 2


def test_rejects_worse_than_production():
    d = evaluate_gate({"auc": 0.82, "recall": 0.70}, GATE, production={"auc": 0.85, "recall": 0.7})
    assert not d.accepted and "production" in d.summary()


def test_accepts_equal_to_production():
    assert evaluate_gate({"auc": 0.85, "recall": 0.70}, GATE, production={"auc": 0.85}).accepted


def test_tolerance_allows_small_drop():
    gate = {**GATE, "max_auc_drop_vs_production": 0.01}
    assert evaluate_gate({"auc": 0.845, "recall": 0.7}, gate, production={"auc": 0.85}).accepted


def test_rejects_missing_candidate_metric():
    decision = evaluate_gate({"auc": 0.9}, GATE)
    assert not decision.accepted
    assert "recall" in decision.summary()


def test_rejects_non_finite_metric():
    decision = evaluate_gate({"auc": float("nan"), "recall": 0.7}, GATE)
    assert not decision.accepted
    assert "auc" in decision.summary()


def test_rejects_missing_production_baseline_metric():
    decision = evaluate_gate(
        {"auc": 0.9, "recall": 0.7}, GATE, production={"recall": 0.7}
    )
    assert not decision.accepted
    assert "production metric 'auc'" in decision.summary()


# --- generic rules used by the other use cases (Stage K) ---
REGRESSION_GATE = {"max_rmse": 10.0, "max_mae": 8.0, "max_rmse_rise_vs_production": 0.5}


def test_regression_gate_accepts_low_error():
    assert evaluate_gate({"rmse": 9.0, "mae": 7.0}, REGRESSION_GATE).accepted


def test_regression_gate_rejects_high_error():
    d = evaluate_gate({"rmse": 12.0, "mae": 7.0}, REGRESSION_GATE)
    assert not d.accepted and "rmse 12.0000 > max_rmse" in d.summary()


def test_regression_gate_allows_metrics_above_one():
    d = evaluate_gate({"rmse": 9.0, "mae": 7.0}, REGRESSION_GATE, production={"rmse": 8.8})
    assert d.accepted


def test_regression_gate_rejects_rise_vs_production():
    d = evaluate_gate({"rmse": 9.5, "mae": 7.0}, REGRESSION_GATE, production={"rmse": 8.8})
    assert not d.accepted and "worse than production" in d.summary()


def test_unit_metric_threshold_out_of_range_is_rejected():
    d = evaluate_gate({"pr_auc": 0.8}, {"min_pr_auc": 1.5, "max_pr_auc_drop_vs_production": 0.0})
    assert not d.accepted and "between 0 and 1" in d.summary()


def test_unknown_setting_and_missing_thresholds_fail_closed():
    assert not evaluate_gate({"auc": 0.9}, {"typo_auc": 0.8}).accepted
    assert not evaluate_gate({"auc": 0.9}, {}).accepted


def test_production_without_comparison_rule_fails_closed():
    d = evaluate_gate({"rmse": 1.0}, {"max_rmse": 2.0}, production={"rmse": 1.0})
    assert not d.accepted and "vs_production" in d.summary()
