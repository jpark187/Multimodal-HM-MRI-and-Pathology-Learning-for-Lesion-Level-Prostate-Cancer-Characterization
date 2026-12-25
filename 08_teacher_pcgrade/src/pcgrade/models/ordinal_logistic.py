"""Ordinal logistic model for small tabular data (Frank and Hall, 2001).

One L2 logistic regression per threshold P(gs_class > k), each with median imputation, standardization and
C chosen by patient-grouped inner CV. Probabilities are made monotone across thresholds. A threshold with
fewer than MIN_PER_CLASS lesions on either side in the training fold predicts the training prevalence.
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MIN_PER_CLASS = 3
C_GRID = (0.01, 0.03, 0.1, 0.3, 1.0)


def _fit_threshold(X: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int):
    if min(y.sum(), (1 - y).sum()) < MIN_PER_CLASS:
        return float(y.mean())
    pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(max_iter=5000, random_state=seed))
    n_inner = min(3, len(np.unique(groups)))
    search = GridSearchCV(pipe, {"logisticregression__C": list(C_GRID)}, cv=GroupKFold(n_inner),
                          scoring="neg_log_loss", error_score=np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", (ConvergenceWarning, UserWarning, RuntimeWarning))
        search.fit(X, y, groups=groups)
    return search.best_estimator_


def fit_ordinal(X: np.ndarray, y: np.ndarray, groups: np.ndarray, n_classes: int, seed: int = 0) -> list:
    return [_fit_threshold(X, (y > k).astype(int), groups, seed) for k in range(n_classes - 1)]


def predict_ordinal(models: list, X: np.ndarray) -> np.ndarray:
    """(n, K-1) monotone probabilities P(y > k)."""
    cols = [np.full(len(X), m) if isinstance(m, float) else m.predict_proba(X)[:, 1] for m in models]
    return np.minimum.accumulate(np.column_stack(cols), axis=1)
