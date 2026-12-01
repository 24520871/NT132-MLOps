"""MovieLens data: load the real ratings CSV, clean, validate, per-user stratified split."""
import pandas as pd
from sklearn.model_selection import train_test_split

from mlops.data import ingest, validation
from usecases.recsys.schema import FEATURE_COLUMNS, ITEM, SCHEMA, TARGET, USER


def clean(raw: pd.DataFrame, min_user_ratings: int = 1) -> pd.DataFrame:
    """Keep userId/movieId/rating, reject duplicate pairs, drop users with too few ratings."""
    validation.check_columns(raw, FEATURE_COLUMNS + [TARGET])
    df = raw[FEATURE_COLUMNS + [TARGET]].copy()
    if df.duplicated(FEATURE_COLUMNS).any():
        raise validation.DataValidationError(["duplicate (userId, movieId) ratings"])
    counts = df[USER].map(df[USER].value_counts())
    return df[counts >= min_user_ratings].reset_index(drop=True)


def load_data(cfg: dict) -> pd.DataFrame:
    df = clean(ingest.read_csv(ingest.locate(cfg["data"])), int(cfg["split"].get("min_user_ratings", 1)))
    validation.validate(df, SCHEMA)
    return df


def load_titles(cfg: dict) -> dict[int, str]:
    """movieId -> title from movies.csv (optional `data.items_path`; missing file fails loudly)."""
    if not cfg["data"].get("items_path"):
        return {}
    movies = ingest.read_csv(ingest.locate({**cfg["data"], "path": cfg["data"]["items_path"]}))
    validation.check_columns(movies, [ITEM, "title"])
    return dict(zip(movies[ITEM].astype(int), movies["title"].astype(str)))


def split_data(df: pd.DataFrame, cfg: dict):
    """Random split stratified by user, so every user has ratings in both parts."""
    X, y = df[FEATURE_COLUMNS], df[TARGET]
    return train_test_split(
        X, y, test_size=cfg["split"]["test_size"], stratify=df[USER], random_state=cfg["split"]["seed"]
    )
