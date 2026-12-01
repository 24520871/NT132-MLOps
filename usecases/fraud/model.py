"""Fraud models: class-weighted logistic regression baseline and XGBoost, as sklearn Pipelines."""
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from usecases.fraud.features import build_preprocessor


def build_models(cfg: dict, y_train) -> dict[str, Pipeline]:
    """Imbalance (about 1:578) is handled with weights computed from the training labels only."""
    seed = cfg["split"]["seed"]
    ratio = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    xgb_params = dict(cfg["models"]["xgboost"])
    power = float(xgb_params.pop("pos_weight_power", 1.0))
    return {
        "logreg": Pipeline(
            [
                ("prep", build_preprocessor()),
                (
                    "clf",
                    LogisticRegression(class_weight="balanced", random_state=seed, **cfg["models"]["logreg"]),
                ),
            ]
        ),
        "xgboost": Pipeline(
            [
                ("prep", build_preprocessor()),
                (
                    "clf",
                    XGBClassifier(
                        scale_pos_weight=ratio**power,
                        random_state=seed,
                        eval_metric="aucpr",
                        n_jobs=-1,
                        **xgb_params,
                    ),
                ),
            ]
        ),
    }
