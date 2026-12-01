"""Recommenders with a scikit-learn interface, so the platform can train, log and serve them.

Both are fit on (userId, movieId) -> rating and expose:
- predict(X): relevance score for each (userId, movieId) row (used for the MLflow signature / Gate 2)
- recommend(users, k): top-k unseen movies per user (used for precision@k)
- recommend_one(user, k): [(movieId, score)] for the API; unknown users get the popularity list
"""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator
from sklearn.decomposition import TruncatedSVD

from usecases.recsys.data import load_titles
from usecases.recsys.schema import ITEM, USER


class PopularityRecommender(BaseEstimator):
    """Ranks movies by how many users liked them (rating >= min_rating)."""

    def __init__(self, min_rating: float = 4.0, item_titles: dict | None = None):
        self.min_rating = min_rating
        self.item_titles = item_titles

    def _fit_common(self, X: pd.DataFrame, y) -> None:
        y = np.asarray(y, dtype=float)
        users = X[USER].to_numpy()
        items = X[ITEM].to_numpy()
        self.item_ids_ = np.unique(items)
        self.user_ids_ = np.unique(users)
        self.item_index_ = {int(i): n for n, i in enumerate(self.item_ids_)}
        self.user_index_ = {int(u): n for n, u in enumerate(self.user_ids_)}
        self.n_items_ = len(self.item_ids_)
        self.seen_ = pd.Series(items).groupby(users).agg(lambda s: set(int(v) for v in s)).to_dict()
        likes = pd.Series((y >= self.min_rating).astype(float)).groupby(items).sum()
        counts = pd.Series(1.0, index=range(len(items))).groupby(items).sum()
        score = likes.reindex(self.item_ids_).to_numpy() + 1e-6 * counts.reindex(self.item_ids_).to_numpy()
        self.popularity_ = score / max(score.max(), 1e-12)  # in [0, 1]

    def fit(self, X: pd.DataFrame, y):
        self._fit_common(X, y)
        return self

    # --- scoring ---------------------------------------------------------------------------
    def _user_scores(self, user: int) -> np.ndarray:
        return self.popularity_

    def _top(self, user: int, k: int) -> list[tuple[int, float]]:
        known = int(user) in self.user_index_
        scores = (self._user_scores(int(user)) if known else self.popularity_).astype(float).copy()
        for item in self.seen_.get(int(user), ()):
            scores[self.item_index_[item]] = -np.inf
        k = min(k, int(np.isfinite(scores).sum()))
        if k <= 0:
            return []
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        return [(int(self.item_ids_[i]), float(scores[i])) for i in top]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        out = np.zeros(len(X))
        for n, (user, item) in enumerate(zip(X[USER].to_numpy(), X[ITEM].to_numpy())):
            j = self.item_index_.get(int(item))
            if j is not None:
                out[n] = self._user_scores(int(user))[j] if int(user) in self.user_index_ else self.popularity_[j]
        return out

    def recommend(self, users, k: int) -> dict[int, list[int]]:
        return {int(u): [item for item, _ in self._top(int(u), k)] for u in users}

    def recommend_one(self, user: int, k: int) -> list[tuple[int, float]]:
        return self._top(int(user), k)

    def title(self, item: int) -> str | None:
        return (self.item_titles or {}).get(int(item))


class SVDRecommender(PopularityRecommender):
    """PureSVD (Cremonesi et al., 2010): truncated SVD of the user x movie rating matrix
    (unrated = 0); a user's score for a movie is the reconstructed matrix entry."""

    def __init__(
        self, n_components: int = 50, min_rating: float = 4.0, item_titles: dict | None = None, random_state=0
    ):
        super().__init__(min_rating=min_rating, item_titles=item_titles)
        self.n_components = n_components
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y):
        self._fit_common(X, y)
        rows = X[USER].map(self.user_index_).to_numpy()
        cols = X[ITEM].map(self.item_index_).to_numpy()
        matrix = csr_matrix(
            (np.asarray(y, dtype=float), (rows, cols)), shape=(len(self.user_ids_), self.n_items_)
        )
        n = max(1, min(self.n_components, min(matrix.shape) - 1))
        svd = TruncatedSVD(n_components=n, random_state=self.random_state)
        self.user_factors_ = svd.fit_transform(matrix)  # U * Sigma
        self.item_factors_ = svd.components_            # V^T
        return self

    def _user_scores(self, user: int) -> np.ndarray:
        return self.user_factors_[self.user_index_[user]] @ self.item_factors_


def build_models(cfg: dict, y_train=None) -> dict[str, PopularityRecommender]:
    titles = load_titles(cfg)
    seed = cfg["split"]["seed"]
    return {
        "popularity": PopularityRecommender(item_titles=titles, **cfg["models"]["popularity"]),
        "svd": SVDRecommender(item_titles=titles, random_state=seed, **cfg["models"]["svd"]),
    }
