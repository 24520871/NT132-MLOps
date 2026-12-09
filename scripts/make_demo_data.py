"""Build a demo set from the real held-out test split: unlabeled inputs plus a separate answer key.

Reproduces the exact train/test split used for training (same config, same seed), so the customers
written here are ones the model never saw. Writes (default folder data/demo/, git-ignored):
  demo_input.csv   the 19 feature columns only: no Churn, no customerID (the API forbids extra fields)
  demo_labels.csv  row_id, customerID, Churn (0/1), in the same row order as demo_input.csv

Run:  python -m scripts.make_demo_data
Real data from the IBM Telco CSV, not synthetic. It is a hold-out from the same source, not an external dataset.
"""
import argparse
from pathlib import Path

import pandas as pd

from mlops.config import load_config, resolve_path
from mlops.data import ingest
from usecases.churn.data import load_data, split_data
from usecases.churn.schema import FEATURE_COLUMNS, TARGET


def make_demo_data(out_dir: str | Path = "data/demo") -> dict:
    cfg = load_config("churn")
    raw = ingest.read_csv(ingest.locate(cfg["data"]))
    df = load_data(cfg)  # cleaned + validated; keeps the raw row numbers as its index
    X_train, X_test, _, y_test = split_data(df, cfg)

    overlap = set(X_train.index) & set(X_test.index)
    if overlap:
        raise RuntimeError(f"{len(overlap)} demo rows also appear in the training set")

    out = resolve_path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    input_path, labels_path = out / "demo_input.csv", out / "demo_labels.csv"

    X_test[FEATURE_COLUMNS].to_csv(input_path, index=False)
    pd.DataFrame(
        {
            "row_id": X_test.index,
            "customerID": raw.loc[X_test.index, "customerID"].to_numpy(),
            TARGET: y_test.to_numpy(),
        }
    ).to_csv(labels_path, index=False)

    return {
        "rows": len(X_test),
        "churners": int(y_test.sum()),
        "churn_rate": float(y_test.mean()),
        "input": input_path,
        "labels": labels_path,
        "seed": cfg["split"]["seed"],
        "test_size": cfg["split"]["test_size"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the unlabeled demo input and its answer key")
    parser.add_argument("--out-dir", default="data/demo", help="Output folder (default: data/demo)")
    args = parser.parse_args()
    s = make_demo_data(args.out_dir)
    print(f"Hold-out split: seed={s['seed']}, test_size={s['test_size']}")
    print(f"{s['rows']} customers, {s['churners']} churners ({s['churn_rate']:.1%})")
    print(f"Inputs (no labels): {s['input']}")
    print(f"Answer key:         {s['labels']}")


if __name__ == "__main__":
    main()
