"""Fraud preprocessing: V1..V28 are already PCA outputs; Amount is heavy-tailed -> log1p, then scale."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from usecases.fraud.schema import PCA_COLUMNS


def build_preprocessor() -> ColumnTransformer:
    amount = Pipeline([("log", FunctionTransformer(np.log1p)), ("scale", StandardScaler())])
    return ColumnTransformer([("pca", StandardScaler(), PCA_COLUMNS), ("amount", amount, ["Amount"])])
