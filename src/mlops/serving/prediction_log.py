"""Append-only prediction log (JSON Lines) that the drift / performance monitors read (Stage H).

One line per served prediction:
  {"ts": "...Z", "model_name": "churn", "model_version": "1", "probability": 0.73,
   "prediction": 1, "features": {"tenure": 5, ...}, "request_id": "..."}   (request_id only if sent)

Delayed ground truth (`POST /feedback/<usecase>`) goes to `ground_truth.jsonl` next to it:
  {"ts": "...Z", "model_name": "churn", "request_id": "...", "actual": 1}
The monitor joins the two on request_id (never on row order) to compute recall/AUC.

Enabled by env PREDICTION_LOG_PATH (unset = disabled, so tests and plain `uvicorn` write nothing).
Logging must never break serving: any I/O error is logged and swallowed.
"""
import json
import logging
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

GROUND_TRUTH_FILE = "ground_truth.jsonl"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class PredictionLog:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.ground_truth_path = self.path.with_name(GROUND_TRUTH_FILE)
        self._lock = threading.Lock()

    @classmethod
    def from_env(cls) -> "PredictionLog | None":
        path = os.getenv("PREDICTION_LOG_PATH")
        return cls(path) if path else None

    def _append(self, path: Path, record: dict) -> bool:
        try:
            with self._lock:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")
            return True
        except OSError:
            log.warning("could not write %s", path, exc_info=True)
            return False

    def record(
        self,
        features: dict,
        probability: float,
        prediction: int,
        model_name: str,
        model_version: str,
        request_id: str | None = None,
    ) -> None:
        record = {
            "ts": _now(),
            "model_name": model_name,
            "model_version": model_version,
            "probability": probability,
            "prediction": prediction,
            "features": features,
        }
        if request_id:
            record["request_id"] = request_id
        self._append(self.path, record)

    def record_ground_truth(self, model_name: str, request_id: str, actual: int) -> bool:
        """Returns False when the label could not be written (the caller reports it, unlike predictions)."""
        return self._append(
            self.ground_truth_path,
            {"ts": _now(), "model_name": model_name, "request_id": request_id, "actual": int(actual)},
        )


def read_prediction_log(path: str | Path) -> pd.DataFrame:
    """Load the log as a flat frame: ts, model_name, model_version, probability, prediction + one column per feature."""
    rows = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        return pd.DataFrame()
    df = pd.json_normalize(rows, sep=".").rename(columns=lambda c: c.removeprefix("features."))
    df["ts"] = pd.to_datetime(df["ts"])
    return df


def read_ground_truth(path: str | Path) -> pd.DataFrame:
    """Delayed labels: ts, model_name, request_id, actual. A request labeled twice keeps its latest label."""
    path = Path(path)
    columns = ["ts", "model_name", "request_id", "actual"]
    if not path.exists():
        return pd.DataFrame(columns=columns)
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows:
        return pd.DataFrame(columns=columns)
    df = pd.DataFrame(rows, columns=columns)
    df["ts"] = pd.to_datetime(df["ts"])
    return df.sort_values("ts").drop_duplicates(["model_name", "request_id"], keep="last").reset_index(drop=True)
