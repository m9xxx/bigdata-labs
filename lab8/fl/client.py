"""Локальный клиент Flower: данные не покидают клиента, наружу только веса."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def train_local(X, y, coef=None, intercept=None, seed: int = 42):
    clf = LogisticRegression(max_iter=200, random_state=seed)
    if coef is not None:
        clf.coef_ = coef
        clf.intercept_ = intercept
        clf.classes_ = np.array([0, 1])
    clf.fit(X, y)
    return clf


def evaluate(clf, X, y) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, clf.predict_proba(X)[:, 1]))
