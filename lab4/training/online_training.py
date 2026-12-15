from __future__ import annotations

import numpy as np
import pandas as pd
from river import linear_model, optim, preprocessing
from data_prep import FEATURE_COLS, TARGET
from training.metrics_util import mape, wmape

ONLINE_FEATURES = FEATURE_COLS


def build_online_model():
    return preprocessing.StandardScaler() | linear_model.LinearRegression(
        optimizer=optim.SGD(0.01), intercept_lr=0.01
    )


def run_online_stream(test: pd.DataFrame, batch_preds: np.ndarray, warmup: pd.DataFrame | None = None) -> dict:
    model = build_online_model()
    if warmup is not None and len(warmup):
        for row in warmup.itertuples(index=False):
            x = {c: float(getattr(row, c) or 0.0) for c in ONLINE_FEATURES}
            model.learn_one(x, float(getattr(row, TARGET)))
    online_preds = []
    y = test[TARGET].to_numpy(dtype=float)
    for row in test.itertuples(index=False):
        x = {c: float(getattr(row, c) or 0.0) for c in ONLINE_FEATURES}
        y_hat = max(0.0, float(model.predict_one(x) or 0.0))
        online_preds.append(y_hat)
        model.learn_one(x, float(getattr(row, TARGET)))
    online_preds = np.array(online_preds)
    batch_preds = np.asarray(batch_preds, dtype=float)
    return {
        "online_preds": online_preds,
        "mape_online": mape(y, online_preds),
        "mape_batch": mape(y, batch_preds),
        "wmape_online": wmape(y, online_preds),
        "wmape_batch": wmape(y, batch_preds),
        "online_batch_difference": float(mape(y, online_preds) - mape(y, batch_preds)),
        "mean_abs_pred_diff": float(np.mean(np.abs(online_preds - batch_preds))),
    }
