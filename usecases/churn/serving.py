"""Churn serving adapter: request/response schema + how to turn the model output into a response.

Every use case has a `serving.py` with the same names; the API registers `POST /predict/<usecase>`.
"""
import pandas as pd

from mlops.serving.schemas import ChurnRequest as Request
from mlops.serving.schemas import PredictionResponse as Response
from mlops.serving.metrics import Observation
from usecases.churn.schema import FEATURE_COLUMNS

SUMMARY = "Predict churn"


def predict(model, req: Request, cfg: dict, model_name: str, version: str) -> Response:
    frame = pd.DataFrame([req.model_dump()])[FEATURE_COLUMNS]
    proba = float(model.predict_proba(frame)[0, 1])
    pred = int(proba >= cfg["threshold"])
    return Response(
        prediction=pred,
        label="churn" if pred else "no_churn",
        probability=proba,
        threshold=cfg["threshold"],
        model_name=model_name,
        model_version=version,
    )


def observe(resp: Response) -> tuple[str, float, int]:
    """(label, probability, prediction) for the churn_* Prometheus metrics and the drift prediction log."""
    return resp.label, resp.probability, resp.prediction


def summarize(resp: Response) -> Observation:
    """Per-use-case Grafana metrics (predictions_total / prediction_probability)."""
    return Observation(label=resp.label, probability=resp.probability)
