"""Пакетное обучение LightGBM и регистрация в MLflow."""
from __future__ import annotations

from pathlib import Path

import joblib
import lightgbm as lgb
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient

from config import ARTIFACT_DIR, MLRUNS_DIR
from data_prep import CAT_COLS, FEATURE_COLS, TARGET
from training.metrics_util import mae, mape, rmse, wmape

MODEL_NAME = "DemandForecastModel"


def set_tracking() -> None:
    MLRUNS_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(MLRUNS_DIR.as_uri())
    mlflow.set_experiment("lab4-demand")


def _xy(df: pd.DataFrame):
    X = df[FEATURE_COLS].copy()
    for c in CAT_COLS:
        X[c] = X[c].astype("category")
    y = df[TARGET].astype(float)
    return X, y


def train_lgbm(train: pd.DataFrame, val: pd.DataFrame, params: dict | None = None):
    params = params or {
        "n_estimators": 400,
        "learning_rate": 0.05,
        "num_leaves": 48,
        "max_depth": 8,
        "min_child_samples": 40,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
        "verbosity": -1,
    }
    X_tr, y_tr = _xy(train)
    X_va, y_va = _xy(val)
    model = lgb.LGBMRegressor(**params)
    model.fit(
        X_tr,
        y_tr,
        eval_set=[(X_va, y_va)],
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )
    return model


def evaluate(model, df: pd.DataFrame) -> dict:
    X, y = _xy(df)
    pred = np.clip(model.predict(X), 0, None)
    return {
        "mape": mape(y, pred),
        "wmape": wmape(y, pred),
        "mae": mae(y, pred),
        "rmse": rmse(y, pred),
        "n": int(len(df)),
        "pred": pred,
    }


def naive_seasonal(df: pd.DataFrame) -> np.ndarray:
    # baseline: тот же час неделю назад, иначе вчера
    lag = df["lag_168"].fillna(df["lag_24"]).fillna(df["lag_1"]).to_numpy()
    return np.clip(lag, 0, None)


def log_and_register(model, params: dict, metrics: dict, artifact_name: str = "model"):
    set_tracking()
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    path = ARTIFACT_DIR / "demand_lgbm.joblib"
    joblib.dump(model, path)
    with mlflow.start_run(run_name="batch-lgbm") as run:
        mlflow.log_params(params)
        mlflow.log_metrics({k: v for k, v in metrics.items() if np.isscalar(v)})
        mlflow.sklearn.log_model(model, artifact_name)
        model_uri = f"runs:/{run.info.run_id}/{artifact_name}"
        try:
            mv = mlflow.register_model(model_uri, MODEL_NAME)
            client = MlflowClient()
            # В MLflow 2 aliases вместо deprecated stages
            try:
                client.set_registered_model_alias(MODEL_NAME, "production", mv.version)
            except Exception:
                client.transition_model_version_stage(
                    name=MODEL_NAME, version=mv.version, stage="Production"
                )
            registered = True
            version = mv.version
        except Exception as exc:
            registered = False
            version = None
            mlflow.set_tag("registry_error", str(exc)[:200])
        mlflow.log_artifact(str(path))
        return {
            "run_id": run.info.run_id,
            "registered": registered,
            "version": version,
            "model_path": str(path),
        }


def load_production_model():
    set_tracking()
    try:
        return mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@production")
    except Exception:
        try:
            return mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/Production")
        except Exception:
            return joblib.load(ARTIFACT_DIR / "demand_lgbm.joblib")
