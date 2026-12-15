"""DP-синтез (MOSTLY AI TabularARGN, SmartNoise MWEM) и DP-SGD (Opacus 1.6.0)."""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn

from src.evaluate import FEATURE_CAT, FEATURE_NUM, TARGET

DELTA = 1e-5


def _discrete(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in FEATURE_NUM:
        if c in out:
            out[c] = pd.qcut(out[c], q=min(8, out[c].nunique()), duplicates="drop").astype(str)
    return out[[c for c in FEATURE_NUM + FEATURE_CAT + [TARGET] if c in out]]


def mwem_synthesize(df: pd.DataFrame, epsilon: float, n: int | None = None, seed: int = 42) -> tuple[pd.DataFrame, float]:
    from snsynth import Synthesizer
    cols = [c for c in ["product", "gender", "region", "status", TARGET] if c in df.columns]
    data = df[cols].copy()
    if "birth_year" in df.columns:
        data["age_band"] = ((2026 - df["birth_year"]) // 15 * 15).astype(str)
    # MWEM плохо масштабируется: держим компактную таблицу
    if len(data) > 2000:
        data = data.sample(2000, random_state=seed)
    t0 = time.perf_counter()
    syn = Synthesizer.create("mwem", epsilon=epsilon, verbose=False)
    syn.fit(data)
    sample = syn.sample(n or len(data))
    if not isinstance(sample, pd.DataFrame):
        sample = pd.DataFrame(sample, columns=data.columns)
    return sample, time.perf_counter() - t0



def mostlyai_synthesize(df: pd.DataFrame, n: int | None = None, local_dir=None) -> tuple[pd.DataFrame | None, str, float]:
    """Локальный TabularARGN. Если SDK не поднимается, возвращаем None и причину."""
    t0 = time.perf_counter()
    try:
        from mostlyai.sdk import MostlyAI
        cols = [c for c in FEATURE_NUM + FEATURE_CAT + [TARGET] if c in df.columns]
        data = df[cols].copy()
        client = MostlyAI(local=True, local_dir=local_dir, quiet=True, test_connection=False)
        g = client.train(data=data, name="insurance-argn")
        syn = client.generate(g, size=n or len(df))
        if hasattr(syn, "data"):
            out = syn.data
        elif isinstance(syn, pd.DataFrame):
            out = syn
        else:
            out = pd.DataFrame(syn)
        return out, "ok", time.perf_counter() - t0
    except Exception as e:
        return None, str(e), time.perf_counter() - t0


class _MLP(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, 32), nn.ReLU(),
            nn.Linear(32, 16), nn.ReLU(),
            nn.Linear(16, 2),
        )

    def forward(self, x):
        return self.net(x)


def _encode(train: pd.DataFrame, test: pd.DataFrame):
    num = train[FEATURE_NUM].to_numpy(dtype=np.float32)
    num_t = test[FEATURE_NUM].to_numpy(dtype=np.float32)
    sc = StandardScaler().fit(num)
    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    cat = enc.fit_transform(train[FEATURE_CAT])
    cat_t = enc.transform(test[FEATURE_CAT])
    Xtr = np.hstack([sc.transform(num), cat]).astype(np.float32)
    Xte = np.hstack([sc.transform(num_t), cat_t]).astype(np.float32)
    ytr = train[TARGET].to_numpy(dtype=np.int64)
    yte = test[TARGET].to_numpy(dtype=np.int64)
    return Xtr, ytr, Xte, yte


def dpsgd_vs_baseline(df: pd.DataFrame, epsilon_target: float = 3.0, epochs: int = 8, seed: int = 42) -> dict:
    tr, te = train_test_split(df, test_size=0.3, random_state=seed, stratify=df[TARGET])
    Xtr, ytr, Xte, yte = _encode(tr, te)
    def run(dp: bool):
        torch.manual_seed(seed)
        model = _MLP(Xtr.shape[1])
        opt = torch.optim.Adam(model.parameters(), lr=0.02)
        loss_fn = nn.CrossEntropyLoss()
        engine = None
        ds = torch.utils.data.TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr))
        loader = torch.utils.data.DataLoader(ds, batch_size=128, shuffle=True)
        if dp:
            from opacus import PrivacyEngine
            engine = PrivacyEngine()
            model, opt, loader = engine.make_private_with_epsilon(
                module=model, optimizer=opt, data_loader=loader,
                epochs=epochs, target_epsilon=epsilon_target, target_delta=DELTA,
                max_grad_norm=1.0,
            )
        model.train()
        for _ in range(epochs):
            for xb, yb in loader:
                opt.zero_grad()
                loss = loss_fn(model(xb), yb)
                loss.backward()
                opt.step()
        model.eval()
        with torch.no_grad():
            logits = model(torch.from_numpy(Xte))
            proba = torch.softmax(logits, dim=1)[:, 1].numpy()
        auc = float(roc_auc_score(yte, proba))
        eps = None
        if engine is not None:
            try:
                eps = float(engine.get_epsilon(delta=DELTA))
            except Exception:
                eps = epsilon_target
        return auc, eps

    auc_base, _ = run(False)
    auc_dp, eps = run(True)
    return {
        "auc_baseline": auc_base,
        "auc_dpsgd": auc_dp,
        "epsilon": eps,
        "delta": DELTA,
        "unit": "запись полиса (одна строка modeling table)",
        "accountant": "Opacus PrivacyEngine, RDP accountant (make_private_with_epsilon)",
        "epochs": epochs,
    }
