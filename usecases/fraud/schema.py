"""Schema of the ULB credit-card fraud data (Kaggle mlg-ulb/creditcardfraud, OpenML 1597).

V1..V28 are PCA components released by the data owner (original features are confidential),
Amount is the transaction amount (EUR), Class is 1 for fraud. `Time` (seconds since the first
transaction in the 2-day capture window) is dropped: it does not generalize to new transactions.
"""
from typing import Any

TARGET = "Class"
DROP_COLUMNS = ["Time"]
PCA_COLUMNS = [f"V{i}" for i in range(1, 29)]

SCHEMA: dict[str, Any] = {
    "min_rows": 1000,
    "columns": {
        **{c: {"kind": "numeric"} for c in PCA_COLUMNS},
        "Amount": {"kind": "numeric", "min": 0, "max": 100000},
    },
}

FEATURE_COLUMNS = list(SCHEMA["columns"])
