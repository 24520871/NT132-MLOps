import pandas as pd
import pytest

from mlops.serving.schemas import ChurnRequest
from scripts.demo_drift import apply_mode
from tests.conftest import make_raw_frame
from usecases.churn import data
from usecases.churn.schema import FEATURE_COLUMNS


@pytest.fixture
def frame():
    df = data.clean(make_raw_frame(n=200, seed=3))
    return df[FEATURE_COLUMNS].reset_index(drop=True), df["Churn"].reset_index(drop=True)


@pytest.mark.parametrize("mode", ["normal", "shifted", "recall_drop"])
def test_every_mode_stays_a_valid_api_request(frame, mode):
    X, churn = frame
    for row in apply_mode(X, churn, mode).to_dict(orient="records"):
        ChurnRequest(**{k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()})


def test_normal_leaves_customers_unchanged(frame):
    X, churn = frame
    pd.testing.assert_frame_equal(apply_mode(X, churn, "normal"), X)


def test_recall_drop_only_disguises_real_churners(frame):
    X, churn = frame
    out = apply_mode(X, churn, "recall_drop")
    churners = churn == 1
    assert (out.loc[churners, "Contract"] == "Two year").all() and (out.loc[churners, "tenure"] == 72).all()
    pd.testing.assert_frame_equal(out[~churners], X[~churners])


def test_unknown_mode_fails(frame):
    with pytest.raises(ValueError):
        apply_mode(*frame, "chaos")
