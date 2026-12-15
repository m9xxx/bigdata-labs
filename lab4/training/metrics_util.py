from __future__ import annotations

import numpy as np
import pandas as pd


def mape(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true > 0
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(np.abs(y_true[mask] - y_pred[mask]) / y_true[mask]))


def wmape(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.abs(y_true).sum()
    if denom == 0:
        return float("nan")
    return float(np.abs(y_true - y_pred).sum() / denom)


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def forecast_cost(y_true, y_pred, cost_under: float, cost_over: float) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    under = np.clip(-err, 0, None).sum() * cost_under
    over = np.clip(err, 0, None).sum() * cost_over
    return float(under + over)


def pinball(y_true, q_pred, alpha: float) -> float:
    y = np.asarray(y_true, dtype=float)
    q = np.asarray(q_pred, dtype=float)
    return float(np.mean(np.where(y >= q, alpha * (y - q), (1 - alpha) * (q - y))))


def mase(y_true, y_pred, y_insample, season: int = 24) -> float:
    y_insample = np.asarray(y_insample, dtype=float)
    if len(y_insample) <= season:
        scale = np.mean(np.abs(np.diff(y_insample))) or 1.0
    else:
        scale = np.mean(np.abs(y_insample[season:] - y_insample[:-season])) or 1.0
    return mae(y_true, y_pred) / scale
