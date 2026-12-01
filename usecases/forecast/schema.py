"""Schema of the Store Item Demand data (Kaggle demand-forecasting-kernels-only, train.csv).

One row per (date, store, item) with the number of units sold that day. The model input is only
`date`, `store`, `item`; calendar features are derived inside the model pipeline (features.py),
so serving needs nothing else.
"""
from typing import Any

TARGET = "sales"
DATE_COLUMN = "date"
N_STORES = 10
N_ITEMS = 50

SCHEMA: dict[str, Any] = {
    "min_rows": 1000,
    "columns": {
        "store": {"kind": "numeric", "min": 1, "max": N_STORES},
        "item": {"kind": "numeric", "min": 1, "max": N_ITEMS},
        "sales": {"kind": "numeric", "min": 0, "max": 100000},
    },
}

FEATURE_COLUMNS = [DATE_COLUMN, "store", "item"]
