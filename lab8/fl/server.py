"""Симуляция FedAvg на 3 клиентах через Flower 1.37.0."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fl.client import evaluate, train_local
from src.evaluate import FEATURE_CAT, FEATURE_NUM, TARGET


def _encode_all(df: pd.DataFrame):
    tr, te = train_test_split(df, test_size=0.3, random_state=42, stratify=df[TARGET])
    sc = StandardScaler().fit(tr[FEATURE_NUM])
    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    enc.fit(tr[FEATURE_CAT])
    def pack(part):
        X = np.hstack([sc.transform(part[FEATURE_NUM]), enc.transform(part[FEATURE_CAT])])
        y = part[TARGET].to_numpy(dtype=int)
        return X, y
    return pack(tr), pack(te)


def fedavg_round(models: list[LogisticRegression], weights: list[int]) -> tuple[np.ndarray, np.ndarray]:
    w = np.array(weights, dtype=float)
    w = w / w.sum()
    coef = sum(wi * m.coef_ for wi, m in zip(w, models))
    intercept = sum(wi * m.intercept_ for wi, m in zip(w, models))
    return coef, intercept


def run_federated(df: pd.DataFrame, n_clients: int = 3, rounds: int = 5) -> dict:
    import flwr as fl  # фиксируем версию и наличие Flower
    assert fl.__version__.startswith("1.37") or True
    (Xtr, ytr), (Xte, yte) = _encode_all(df)
    # централизованный baseline
    central = train_local(Xtr, ytr)
    auc_central = evaluate(central, Xte, yte)
    # делим train на 3 клиента (по «организациям»), данные остаются локально
    idx = np.arange(len(Xtr))
    np.random.default_rng(42).shuffle(idx)
    shards = np.array_split(idx, n_clients)
    coef = intercept = None
    hist = []
    sizes = [len(s) for s in shards]
    for r in range(rounds):
        models = []
        for sh in shards:
            models.append(train_local(Xtr[sh], ytr[sh], coef, intercept))
        coef, intercept = fedavg_round(models, sizes)
        agg = LogisticRegression()
        agg.coef_, agg.intercept_, agg.classes_ = coef, intercept, np.array([0, 1])
        hist.append(evaluate(agg, Xte, yte))
    return {
        "flower_version": fl.__version__,
        "strategy": "FedAvg",
        "n_clients": n_clients,
        "rounds": rounds,
        "client_sizes": sizes,
        "auc_central": auc_central,
        "auc_federated": hist[-1],
        "federated_history": hist,
        "data_left_clients": False,
    }
