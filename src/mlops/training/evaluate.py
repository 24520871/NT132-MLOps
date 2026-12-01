"""Evaluation shared by all use cases, one function per task type.

Each use case declares its `task` in config.yaml:
- classification: positive-class probabilities -> AUC, PR-AUC, precision, recall, F1 (+ confusion matrix)
- regression: point forecasts -> MAE, RMSE, sMAPE, R^2
- ranking: top-k recommendations -> precision@k, recall@k, NDCG@k, hit rate@k, catalog coverage
"""
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

TASKS = ("classification", "regression", "ranking")

# Default model-selection metric per task: (metric name, "max" or "min").
DEFAULT_SELECTION = {
    "classification": ("auc", "max"),
    "regression": ("rmse", "min"),
    "ranking": ("precision_at_k", "max"),
}


@dataclass
class Evaluation:
    """What the training runner needs from evaluating one fitted model on the held-out split."""

    metrics: dict[str, float]
    artifacts: dict[str, Any] = field(default_factory=dict)  # name.json -> JSON-able dict
    signature_output: Any = None  # model output used to infer the MLflow signature


def task_of(cfg: dict) -> str:
    task = cfg.get("task", "classification")
    if task not in TASKS:
        raise ValueError(f"Unknown task '{task}' in config for '{cfg.get('name')}'; expected one of {TASKS}")
    return task


def selection_of(cfg: dict) -> tuple[str, str]:
    """(metric, mode) used to pick the best model; config `selection` overrides the task default."""
    metric, mode = DEFAULT_SELECTION[task_of(cfg)]
    sel = cfg.get("selection") or {}
    metric, mode = sel.get("metric", metric), sel.get("mode", mode)
    if mode not in ("max", "min"):
        raise ValueError(f"selection.mode must be 'max' or 'min', got {mode!r}")
    return metric, mode


def evaluate_classifier(y_true, proba, threshold: float = 0.5) -> tuple[dict, dict]:
    """Return (metrics, confusion matrix counts) for positive-class probabilities."""
    y_true = np.asarray(y_true)
    pred = (np.asarray(proba) >= threshold).astype(int)
    metrics = {
        "auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),  # better than AUC for rare positives
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
    }
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return metrics, {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def evaluate_regressor(y_true, y_pred) -> dict[str, float]:
    """MAE, RMSE, sMAPE (percent, 0 when both values are 0) and R^2."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.abs(y_true) + np.abs(y_pred)
    ratio = np.divide(2 * np.abs(y_pred - y_true), denom, out=np.zeros_like(denom), where=denom != 0)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "smape": float(100 * ratio.mean()),
        "r2": float(r2_score(y_true, y_pred)),
    }


def evaluate_ranking(
    recommendations: dict[Any, list], relevant: dict[Any, set], k: int, n_catalog: int | None = None
) -> dict[str, float]:
    """Top-k metrics averaged over users that have at least one relevant held-out item.

    `recommendations[user]` is the ranked list (already excluding items seen in training);
    `relevant[user]` is the set of held-out items the user liked.
    """
    users = [u for u, items in relevant.items() if items]
    if not users:
        raise ValueError("no user has a relevant held-out item; cannot compute ranking metrics")
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    precision, recall, ndcg, hits = [], [], [], []
    shown: set = set()
    for u in users:
        recs = list(recommendations.get(u, []))[:k]
        shown.update(recs)
        gains = np.array([1.0 if item in relevant[u] else 0.0 for item in recs])
        n_hit = gains.sum()
        precision.append(n_hit / k)
        recall.append(n_hit / len(relevant[u]))
        ideal = discounts[: min(len(relevant[u]), k)].sum()
        ndcg.append(float((gains * discounts[: len(gains)]).sum() / ideal))
        hits.append(1.0 if n_hit else 0.0)
    metrics = {
        "precision_at_k": float(np.mean(precision)),
        "recall_at_k": float(np.mean(recall)),
        "ndcg_at_k": float(np.mean(ndcg)),
        "hit_rate_at_k": float(np.mean(hits)),
        "n_eval_users": float(len(users)),
    }
    if n_catalog:
        metrics["catalog_coverage"] = float(len(shown) / n_catalog)
    return metrics


def relevant_items(X_test, y_test, user_col: str, item_col: str, min_rating: float) -> dict[Any, set]:
    """Held-out items each user rated at least `min_rating`."""
    out: dict[Any, set] = defaultdict(set)
    for user, item, rating in zip(X_test[user_col], X_test[item_col], y_test):
        if rating >= min_rating:
            out[user].add(item)
    return dict(out)


def evaluate_model(cfg: dict, model, X_test, y_test) -> Evaluation:
    """Evaluate a fitted model according to the use case's task."""
    task = task_of(cfg)
    if task == "classification":
        proba = model.predict_proba(X_test)[:, 1]
        metrics, confusion = evaluate_classifier(y_test, proba, cfg["threshold"])
        return Evaluation(metrics, {"confusion_matrix.json": confusion}, proba)
    if task == "regression":
        pred = model.predict(X_test)
        return Evaluation(evaluate_regressor(y_test, pred), {}, pred)

    # ranking: the model must expose recommend(users, k) and predict(pairs) -> scores
    rk = cfg["ranking"]
    k = int(rk["k"])
    relevant = relevant_items(X_test, y_test, rk["user_col"], rk["item_col"], rk["relevance_threshold"])
    recs = model.recommend(list(relevant), k)
    n_catalog = getattr(model, "n_items_", None)
    metrics = evaluate_ranking(recs, relevant, k, n_catalog)
    return Evaluation(metrics, {"ranking_eval.json": {"k": k, **metrics}}, model.predict(X_test))
