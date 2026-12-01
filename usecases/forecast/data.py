"""Store-item demand data: load the real CSV, clean, validate, time-based split. Fails loudly if missing."""
import pandas as pd

from mlops.data import ingest, validation
from usecases.forecast.schema import DATE_COLUMN, FEATURE_COLUMNS, SCHEMA, TARGET


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw CSV -> rows sorted by date, `date` kept as an ISO string (the model/API input format)."""
    validation.check_columns(raw, FEATURE_COLUMNS + [TARGET])
    df = raw[FEATURE_COLUMNS + [TARGET]].copy()
    dates = pd.to_datetime(df[DATE_COLUMN], format="%Y-%m-%d", errors="coerce")
    if dates.isna().any():
        raise validation.DataValidationError(
            [f"'{DATE_COLUMN}' has {int(dates.isna().sum())} values that are not YYYY-MM-DD dates"]
        )
    df[DATE_COLUMN] = dates.dt.strftime("%Y-%m-%d")
    if df.duplicated(FEATURE_COLUMNS).any():
        raise validation.DataValidationError(["duplicate (date, store, item) rows"])
    return df.sort_values(FEATURE_COLUMNS, kind="stable").reset_index(drop=True)


def load_data(cfg: dict) -> pd.DataFrame:
    df = clean(ingest.read_csv(ingest.locate(cfg["data"])))
    validation.validate(df, SCHEMA)
    return df


def split_data(df: pd.DataFrame, cfg: dict):
    """Hold out the last `test_days` days. No shuffling: the model never sees the future in training."""
    test_days = int(cfg["split"]["test_days"])
    dates = pd.to_datetime(df[DATE_COLUMN])
    cutoff = dates.max() - pd.Timedelta(days=test_days - 1)
    test = dates >= cutoff
    if test.all() or not test.any():
        raise validation.DataValidationError([f"test_days={test_days} leaves an empty train or test part"])
    X, y = df[FEATURE_COLUMNS], df[TARGET]
    return X[~test], X[test], y[~test], y[test]
