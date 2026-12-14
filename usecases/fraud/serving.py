"""Fraud serving adapter: POST /predict/fraud with the 28 PCA components and the amount."""
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, create_model

from mlops.serving.metrics import Observation

from usecases.fraud.schema import FEATURE_COLUMNS, PCA_COLUMNS

SUMMARY = "Predict whether a card transaction is fraud"

_EXAMPLE = {  # first fraud row (Class = 1) of the public dataset
    "V1": -2.3122265423263, "V2": 1.95199201064158, "V3": -1.60985073229769, "V4": 3.9979055875468,
    "V5": -0.522187864667764, "V6": -1.42654531920595, "V7": -2.53738730624579, "V8": 1.39165724829804,
    "V9": -2.77008927719433, "V10": -2.77227214465915, "V11": 3.20203320709635, "V12": -2.89990738849473,
    "V13": -0.595221881324605, "V14": -4.28925378244217, "V15": 0.389724120274487, "V16": -1.14074717980657,
    "V17": -2.83005567450437, "V18": -0.0168224681808257, "V19": 0.416955705037907, "V20": 0.126910559061474,
    "V21": 0.517232370861764, "V22": -0.0350493686052974, "V23": -0.465211076182388, "V24": 0.320198198514526,
    "V25": 0.0445191674731724, "V26": 0.177839798284401, "V27": 0.261145002567677, "V28": -0.143275874698919,
    "Amount": 0.0,
}  # fmt: skip

Request = create_model(
    "FraudRequest",
    __config__=ConfigDict(extra="forbid", json_schema_extra={"example": _EXAMPLE}),
    **{c: (float, Field(description=f"PCA component {c}")) for c in PCA_COLUMNS},
    Amount=(float, Field(ge=0, le=100000, description="Transaction amount")),
)


class Response(BaseModel):
    prediction: Literal[0, 1]
    label: Literal["fraud", "legit"]
    probability: float = Field(ge=0, le=1, description="Probability the transaction is fraud")
    threshold: float
    model_name: str
    model_version: str


def predict(model, req, cfg: dict, model_name: str, version: str) -> Response:
    frame = pd.DataFrame([req.model_dump()])[FEATURE_COLUMNS]
    proba = float(model.predict_proba(frame)[0, 1])
    pred = int(proba >= cfg["threshold"])
    return Response(
        prediction=pred,
        label="fraud" if pred else "legit",
        probability=proba,
        threshold=cfg["threshold"],
        model_name=model_name,
        model_version=version,
    )


def summarize(resp: Response) -> Observation:
    """Per-use-case Grafana metrics: fraud/legit count and the fraud probability."""
    return Observation(label=resp.label, probability=resp.probability)
