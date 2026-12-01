"""Credit-card fraud data: load the real CSV, clean, validate, stratified split. Fails loudly if missing."""
import pandas as pd
from sklearn.model_selection import train_test_split

from mlops.data import ingest, validation
from usecases.fraud.schema import DROP_COLUMNS, FEATURE_COLUMNS, SCHEMA, TARGET


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw CSV -> features + 0/1 target. Accepts Class as 0/1 numbers or '0'/'1' strings (OpenML)."""
    validation.check_columns(raw, FEATURE_COLUMNS + [TARGET])
    df = raw.drop(columns=[c for c in DROP_COLUMNS if c in raw.columns]).copy()
    target = pd.to_numeric(df[TARGET].astype(str).str.strip().str.strip("'"), errors="coerce")
    if target.isna().any() or not target.isin([0, 1]).all():
        raise validation.DataValidationError([f"'{TARGET}' must be 0/1"])
    df[TARGET] = target.astype(int)
    return df[FEATURE_COLUMNS + [TARGET]]


def load_data(cfg: dict) -> pd.DataFrame:
    df = clean(ingest.read_csv(ingest.locate(cfg["data"])))
    validation.validate(df, SCHEMA)
    if set(df[TARGET].unique()) != {0, 1}:
        raise validation.DataValidationError([f"'{TARGET}' must contain both classes"])
    return df


def split_data(df: pd.DataFrame, cfg: dict):
    """Stratified split keeps the 0.17 % fraud rate in both parts; nothing is fitted before this."""
    X, y = df[FEATURE_COLUMNS], df[TARGET]
    return train_test_split(
        X, y, test_size=cfg["split"]["test_size"], stratify=y, random_state=cfg["split"]["seed"]
    )
