"""Forecast features: calendar columns derived from `date` inside the pipeline (training == serving)."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from usecases.forecast.schema import DATE_COLUMN

CALENDAR_COLUMNS = ["year", "month", "day", "dayofweek", "dayofyear", "weekofyear", "is_weekend"]


def add_calendar(X: pd.DataFrame) -> pd.DataFrame:
    """date (YYYY-MM-DD) -> calendar columns; store and item are kept as integers."""
    d = pd.to_datetime(X[DATE_COLUMN])
    return pd.DataFrame(
        {
            "store": X["store"].astype(int).to_numpy(),
            "item": X["item"].astype(int).to_numpy(),
            "year": d.dt.year.to_numpy(),
            "month": d.dt.month.to_numpy(),
            "day": d.dt.day.to_numpy(),
            "dayofweek": d.dt.dayofweek.to_numpy(),
            "dayofyear": d.dt.dayofyear.to_numpy(),
            "weekofyear": d.dt.isocalendar().week.astype(int).to_numpy(),
            "is_weekend": (d.dt.dayofweek >= 5).astype(int).to_numpy(),
        },
        index=X.index,
    )


def calendar() -> FunctionTransformer:
    return FunctionTransformer(add_calendar)


def linear_preprocessor() -> Pipeline:
    """For the linear model: one-hot store/item/weekday/month, scaled yearly trend."""
    encode = ColumnTransformer(
        [
            ("onehot", OneHotEncoder(handle_unknown="ignore"), ["store", "item", "dayofweek", "month"]),
            ("trend", StandardScaler(), ["year"]),
        ]
    )
    return Pipeline([("calendar", calendar()), ("encode", encode)])
