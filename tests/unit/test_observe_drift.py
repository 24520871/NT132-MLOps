from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from mlops.monitoring.observe_drift import observe, recent_requests

CONFIG = {"model_name": "churn", "monitoring": {"drift_window_rows": 200, "drift_min_rows": 50}}
START = datetime(2026, 12, 9, tzinfo=UTC)


def _reference(n=400, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "tenure": rng.integers(0, 72, n),
            "MonthlyCharges": rng.normal(65, 20, n).clip(0, 200),
            "Contract": rng.choice(["Month-to-month", "One year", "Two year"], n),
        }
    )


def _log(frame, model_name="churn", offset=0):
    out = frame.copy()
    out["ts"] = [START + timedelta(seconds=offset + i) for i in range(len(out))]
    out["model_name"] = model_name
    out["model_version"] = "1"
    out["probability"] = 0.5
    out["prediction"] = 0
    return out


def _metrics(path):
    return {
        line.split()[0]: float(line.split()[1])
        for line in path.read_text().splitlines()
        if line and not line.startswith("#")
    }


def test_similar_traffic_reports_no_drift(tmp_path):
    out = observe(_reference(), _log(_reference(seed=1)), CONFIG, tmp_path / "d.prom", tmp_path / "r.html")
    assert out["status"] == "ok" and out["rows"] == 200
    assert not out["drift_detected"]
    metrics = _metrics(tmp_path / "d.prom")
    assert metrics["data_drift_detected"] == 0 and metrics["data_drift_simulated"] == 0
    assert (tmp_path / "r.html").exists()


def test_shifted_traffic_is_observed_drift_not_simulated(tmp_path):
    shifted = _reference(seed=2)
    shifted["tenure"] = shifted["tenure"] // 6
    shifted["MonthlyCharges"] = shifted["MonthlyCharges"] * 1.6
    shifted["Contract"] = "Month-to-month"
    out = observe(_reference(), _log(shifted), CONFIG, tmp_path / "d.prom", tmp_path / "r.html")
    assert out["drift_detected"] and set(out["drifted_features"]) == {"tenure", "MonthlyCharges", "Contract"}
    metrics = _metrics(tmp_path / "d.prom")
    assert metrics["data_drift_detected"] == 1 and metrics["data_drift_share"] == 1
    assert metrics["data_drift_simulated"] == 0


def test_too_few_requests_removes_stale_metrics(tmp_path):
    stale = tmp_path / "d.prom"
    stale.write_text("data_drift_detected 1\n")
    out = observe(_reference(), _log(_reference().head(10)), CONFIG, stale, tmp_path / "r.html")
    assert out["status"] == "insufficient_data" and out["rows"] == 10
    assert not stale.exists()


def test_window_keeps_only_the_latest_rows_of_this_model():
    old = _log(_reference(seed=3).head(100), offset=0)
    other = _log(_reference(seed=4).head(100), model_name="fraud", offset=1000)
    new = _log(_reference(seed=5).head(150), offset=2000)
    rows = recent_requests(pd.concat([new, old, other]), "churn", ["tenure", "MonthlyCharges", "Contract"], 120)
    assert len(rows) == 120
    pd.testing.assert_frame_equal(rows, new[["tenure", "MonthlyCharges", "Contract"]].tail(120).reset_index(drop=True))


def test_empty_log_is_insufficient(tmp_path):
    out = observe(_reference(), pd.DataFrame(), CONFIG, tmp_path / "d.prom", tmp_path / "r.html")
    assert out["status"] == "insufficient_data" and out["rows"] == 0


def _labeled(frame, actual, prediction, version="1"):
    log = _log(frame)
    log["request_id"] = [f"r{i}" for i in range(len(log))]
    log["model_version"] = version
    log["prediction"] = prediction
    log["probability"] = [0.9 if p else 0.1 for p in prediction]
    truth = pd.DataFrame(
        {"ts": log["ts"], "model_name": "churn", "request_id": log["request_id"], "actual": actual}
    )
    return log, truth


def test_recall_is_computed_from_labels_joined_on_request_id(tmp_path):
    n = 200
    actual = [1] * 100 + [0] * 100
    prediction = [1] * 60 + [0] * 40 + [0] * 100  # 60 of 100 churners caught -> recall 0.6
    log, truth = _labeled(_reference(n, seed=6), actual, prediction)
    out = observe(_reference(), log, CONFIG, tmp_path / "d.prom", tmp_path / "r.html", ground_truth=truth)
    assert out["labeled_rows"] == 200 and out["recall"] == 0.6
    assert _metrics(tmp_path / "d.prom")["model_recall"] == 0.6


def test_recall_uses_only_the_newest_served_version(tmp_path):
    old_log, old_truth = _labeled(_reference(100, seed=7), [1] * 100, [0] * 100, version="1")
    new_log, new_truth = _labeled(_reference(100, seed=8), [1] * 100, [1] * 100, version="2")
    new_log["ts"] = new_log["ts"] + timedelta(hours=1)
    new_log["request_id"] = "n" + new_log["request_id"]
    new_truth["request_id"] = "n" + new_truth["request_id"]
    out = observe(
        _reference(), pd.concat([old_log, new_log]), CONFIG, tmp_path / "d.prom", tmp_path / "r.html",
        ground_truth=pd.concat([old_truth, new_truth]),
    )
    assert out["labeled_rows"] == 100 and out["recall"] == 1.0  # v1's misses are not blamed on v2


def test_recall_window_is_larger_than_the_drift_window(tmp_path):
    early_log, early_truth = _labeled(_reference(300, seed=10), [1] * 300, [0] * 300)  # 300 misses
    late_log, late_truth = _labeled(_reference(200, seed=11), [1] * 200, [1] * 200)    # 200 hits
    late_log["ts"] = late_log["ts"] + timedelta(hours=1)
    late_log["request_id"] = "l" + late_log["request_id"]
    late_truth["request_id"] = "l" + late_truth["request_id"]
    out = observe(  # drift window = 200 rows (CONFIG); recall window default 1500 sees all 500
        _reference(), pd.concat([early_log, late_log]), CONFIG, tmp_path / "d.prom", tmp_path / "r.html",
        ground_truth=pd.concat([early_truth, late_truth]),
    )
    assert out["rows"] == 200 and out["labeled_rows"] == 500 and out["recall"] == 0.4


def test_too_few_labels_export_no_recall(tmp_path):
    log, truth = _labeled(_reference(200, seed=9), [1] * 200, [1] * 200)
    out = observe(_reference(), log, CONFIG, tmp_path / "d.prom", tmp_path / "r.html", ground_truth=truth.head(10))
    assert out["recall"] is None and "need 50" in out["performance_note"]
    assert "model_recall" not in _metrics(tmp_path / "d.prom")


def test_log_missing_a_feature_fails_loudly():
    with pytest.raises(ValueError, match="no column"):
        recent_requests(_log(_reference()).drop(columns="tenure"), "churn", ["tenure"], 10)
