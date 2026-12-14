"""Forecast serving adapter: POST /predict/forecast -> daily unit sales for one store and item."""
import datetime as dt

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from mlops.serving.metrics import Observation

from usecases.forecast.schema import FEATURE_COLUMNS, N_ITEMS, N_STORES

SUMMARY = "Forecast daily unit sales for a store and item"


class Request(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"example": {"date": "2018-01-01", "store": 1, "item": 1, "days": 7}},
    )

    date: dt.date = Field(description="First day to forecast (YYYY-MM-DD)")
    store: int = Field(ge=1, le=N_STORES)
    item: int = Field(ge=1, le=N_ITEMS)
    days: int = Field(default=1, ge=1, le=90, description="Number of consecutive days to forecast")


class DailyForecast(BaseModel):
    date: dt.date
    sales: float = Field(ge=0, description="Forecast units sold")


class Response(BaseModel):
    store: int
    item: int
    forecasts: list[DailyForecast]
    total: float = Field(ge=0, description="Sum of the daily forecasts")
    model_name: str
    model_version: str


def predict(model, req: Request, cfg: dict, model_name: str, version: str) -> Response:
    days = [req.date + dt.timedelta(days=i) for i in range(req.days)]
    frame = pd.DataFrame(
        {"date": [d.isoformat() for d in days], "store": req.store, "item": req.item}
    )[FEATURE_COLUMNS]
    values = [max(0.0, float(v)) for v in model.predict(frame)]
    return Response(
        store=req.store,
        item=req.item,
        forecasts=[DailyForecast(date=d, sales=v) for d, v in zip(days, values)],
        total=sum(values),
        model_name=model_name,
        model_version=version,
    )


def summarize(resp: Response) -> Observation:
    """Per-use-case Grafana metrics: one request, every forecast day's units in prediction_value."""
    return Observation(label="forecast", values=tuple(f.sales for f in resp.forecasts))
