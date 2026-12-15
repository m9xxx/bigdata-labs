"""Уникальное требование варианта 6: интерпретируемость через SHAP."""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap


def explain(model, X: pd.DataFrame, nsamples: int | None = None):
    if nsamples and len(X) > nsamples:
        X = X.sample(nsamples, random_state=42)
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(X)
    if isinstance(values, list):
        values = values[1] if len(values) > 1 else values[0]
    return explainer, np.asarray(values), X


def top_features(shap_values: np.ndarray, columns, k: int = 8) -> list[str]:
    imp = np.mean(np.abs(shap_values), axis=0)
    order = np.argsort(-imp)
    return [columns[i] for i in order[:k]]


def coverage_top_k(shap_values: np.ndarray, k: int = 3, thresh: float = 0.60) -> float:
    """Доля объектов, где топ-k признаков закрывают не меньше thresh абсолютного SHAP."""
    absv = np.abs(shap_values)
    tot = absv.sum(axis=1)
    tot = np.where(tot == 0, 1.0, tot)
    part = np.sort(absv, axis=1)[:, -k:].sum(axis=1) / tot
    return float((part >= thresh).mean())


def row_reasons(shap_values_row, columns, k: int = 3) -> list[dict]:
    absv = np.abs(shap_values_row)
    idx = np.argsort(-absv)[:k]
    return [{"feature": columns[i], "shap": float(shap_values_row[i])} for i in idx]
