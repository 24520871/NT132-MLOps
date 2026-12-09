"""Demo traffic for the monitoring loop: send real held-out Telco customers to the API, then their real outcome.

Every request carries `X-Request-ID`; after the predictions the script posts each customer's true label to
`POST /feedback/churn` (delayed ground truth), so `monitoring_dag` can compute recall on served traffic.
Customers come from the real held-out test split (scripts/make_demo_data.py); the labels are their real labels.

Modes (the input change is deliberate, for the demo; report it as demo traffic, not natural drift):
  normal       customers sent unchanged                         -> no drift, recall close to the gate value
  shifted      10 of 19 features moved (short tenure, high charges, month-to-month, ...)
                                                                -> feature drift -> monitoring_dag retrains
  recall_drop  only the customers who really churned are disguised as loyal ones (long tenure, two-year
               contract, automatic payment), so the model misses them -> recall falls -> inside the
               post-promote watch window monitoring_dag rolls back

Run (API from docker compose with the monitoring overlay, which enables the prediction log):
  python -m scripts.demo_drift normal
  python -m scripts.demo_drift shifted --n 400
  python -m scripts.demo_drift recall_drop --api-url http://<ec2-ip>:8000
Then trigger `monitoring_dag` in Airflow (or wait for its hourly run).
"""
import argparse
import os
import sys
from datetime import UTC, datetime

import httpx
import pandas as pd

from mlops.config import resolve_path
from scripts.make_demo_data import make_demo_data

MODES = ("normal", "shifted", "recall_drop")


def load_demo(out_dir: str = "data/demo") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Held-out inputs + answer key, regenerated from the real CSV when missing."""
    folder = resolve_path(out_dir)
    inputs, labels = folder / "demo_input.csv", folder / "demo_labels.csv"
    if not (inputs.exists() and labels.exists()):
        make_demo_data(out_dir)
    return pd.read_csv(inputs), pd.read_csv(labels)


def apply_mode(X: pd.DataFrame, churn: pd.Series, mode: str) -> pd.DataFrame:
    """Return the request bodies for `mode`; values stay inside the API's schema ranges."""
    X = X.copy()
    if mode == "shifted":
        X["tenure"] = (X["tenure"] // 6).clip(0, 72)
        X["MonthlyCharges"] = (X["MonthlyCharges"] * 1.6).clip(0, 200).round(2)
        X["TotalCharges"] = (X["MonthlyCharges"] * X["tenure"]).clip(0, 10000).round(2)
        X["Contract"] = "Month-to-month"
        X["PaymentMethod"] = "Electronic check"
        X["PaperlessBilling"] = "Yes"
        X["SeniorCitizen"] = 1
        X["Partner"] = "No"
        X["Dependents"] = "No"
        X["gender"] = "Female"
    elif mode == "recall_drop":
        churners = churn.to_numpy() == 1
        X.loc[churners, "tenure"] = 72
        X.loc[churners, "Contract"] = "Two year"
        X.loc[churners, "PaymentMethod"] = "Bank transfer (automatic)"
        X.loc[churners, "PaperlessBilling"] = "No"
        X.loc[churners, "TotalCharges"] = (X.loc[churners, "MonthlyCharges"] * 72).clip(0, 10000).round(2)
    elif mode != "normal":
        raise ValueError(f"unknown mode {mode!r}; choose one of {MODES}")
    return X


def _body(row: dict) -> dict:
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}


def run(mode: str, api_url: str, n: int | None, token: str | None, feedback: bool) -> dict:
    X, labels = load_demo()
    if n:
        X, labels = X.head(n), labels.head(n)
    bodies = apply_mode(X, labels["Churn"], mode)
    tag = f"{mode}-{datetime.now(UTC):%Y%m%dT%H%M%S}"
    headers = {"X-Admin-Token": token} if token else {}

    sent, failed, caught, churners, labeled = 0, 0, 0, 0, 0
    with httpx.Client(base_url=api_url, timeout=15) as client:
        ids = []
        for row, customer, actual in zip(
            bodies.to_dict(orient="records"), labels["customerID"], labels["Churn"], strict=True
        ):
            request_id = f"{customer}-{tag}"
            r = client.post("/predict/churn", json=_body(row), headers={"X-Request-ID": request_id})
            if r.status_code != 200:
                failed += 1
                if failed <= 3:
                    print(f"predict failed: {r.status_code} {r.text[:200]}", file=sys.stderr)
                continue
            sent += 1
            ids.append((request_id, int(actual)))
            churners += int(actual)
            caught += int(actual) * r.json()["prediction"]
        if feedback:  # the real outcome becomes known later; here it is sent right after the predictions
            for request_id, actual in ids:
                r = client.post(
                    "/feedback/churn", json={"request_id": request_id, "actual": actual}, headers=headers
                )
                if r.status_code != 200:
                    raise SystemExit(f"feedback failed: {r.status_code} {r.text[:200]}")
                labeled += 1
    return {
        "mode": mode,
        "sent": sent,
        "failed": failed,
        "labels_sent": labeled,
        "recall_on_this_batch": round(caught / churners, 4) if churners else None,
        "request_id_suffix": tag,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Send demo traffic (real held-out customers) and their labels")
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--api-url", default=os.getenv("API_URL", "http://localhost:8000"))
    parser.add_argument("--n", type=int, default=None, help="Send only the first N customers (default: all 1409)")
    parser.add_argument("--no-feedback", action="store_true", help="Send predictions only, no labels")
    args = parser.parse_args()
    out = run(args.mode, args.api_url, args.n, os.getenv("ADMIN_TOKEN"), not args.no_feedback)
    for key, value in out.items():
        print(f"{key}: {value}")
    print("Demo traffic: real held-out customers" + ("" if args.mode == "normal" else ", deliberately changed"))


if __name__ == "__main__":
    main()
