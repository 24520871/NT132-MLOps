"""Schema of MovieLens ratings (ml-latest-small ratings.csv: userId, movieId, rating, timestamp).

Ratings are 0.5-5.0 stars in half steps. The model input is a (userId, movieId) pair; its output is a
relevance score. Recommendations are the highest-scored movies the user has not rated yet.
"""
from typing import Any

TARGET = "rating"
USER = "userId"
ITEM = "movieId"

SCHEMA: dict[str, Any] = {
    "min_rows": 1000,
    "columns": {
        USER: {"kind": "numeric", "min": 1},
        ITEM: {"kind": "numeric", "min": 1},
        TARGET: {"kind": "numeric", "min": 0.5, "max": 5.0},
    },
}

FEATURE_COLUMNS = [USER, ITEM]
