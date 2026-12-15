"""Три конфигурации LightGBM: таблица / аудио / обе модальности."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from config import SEED, TARGET

TAB_COLS = [
    "char_len", "word_count", "avg_word_len", "unique_char_ratio",
    "digit_count", "comma_count", "has_q_word", "duration",
]


def split_idx(df: pd.DataFrame, seed: int = SEED):
    idx = np.arange(len(df))
    return train_test_split(idx, test_size=0.2, random_state=seed, stratify=df[TARGET])


def train_score(X: pd.DataFrame, y: np.ndarray, idx_train, idx_test, name: str, seed: int = SEED) -> dict:
    model = LGBMClassifier(n_estimators=300, learning_rate=0.05, random_state=seed, verbosity=-1)
    model.fit(X.iloc[idx_train], y[idx_train])
    proba = model.predict_proba(X.iloc[idx_test])[:, 1]
    pred = (proba >= 0.5).astype(int)
    yte = y[idx_test]
    return {
        "name": name,
        "roc_auc": float(roc_auc_score(yte, proba)),
        "accuracy": float(accuracy_score(yte, pred)),
        "f1": float(f1_score(yte, pred, zero_division=0)),
    }


def compare_three(df: pd.DataFrame, emb: np.ndarray, seeds=(42, 17)) -> pd.DataFrame:
    y = df[TARGET].to_numpy()
    emb_df = pd.DataFrame(emb, columns=[f"e_{i}" for i in range(emb.shape[1])])
    both = pd.concat([df[TAB_COLS].reset_index(drop=True), emb_df], axis=1)
    rows = []
    for seed in seeds:
        idx_tr, idx_te = split_idx(df, seed)
        rows.append({**train_score(df[TAB_COLS], y, idx_tr, idx_te, "только таблица", seed), "seed": seed})
        rows.append({**train_score(emb_df, y, idx_tr, idx_te, "только аудио", seed), "seed": seed})
        rows.append({**train_score(both, y, idx_tr, idx_te, "обе модальности", seed), "seed": seed})
    return pd.DataFrame(rows)
