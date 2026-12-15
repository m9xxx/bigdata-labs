"""Синтез: GaussianCopula, CTGAN (SDV 1.38.3) и мультитабличный HMA."""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
from sdv.metadata import MultiTableMetadata, SingleTableMetadata
from sdv.multi_table import HMASynthesizer
from sdv.single_table import CTGANSynthesizer, GaussianCopulaSynthesizer

MODEL_COLS = [
    "product", "start_year", "premium", "coverage_limit", "status",
    "is_claim", "birth_year", "gender", "region", "age", "male_auto",
]


def modeling_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "age" not in out.columns:
        out["age"] = 2026 - out["birth_year"].astype(int)
    out["male_auto"] = ((out["gender"].astype(str) == "М") & out["product"].isin(["ОСАГО", "КАСКО"])).astype(int)
    cols = [c for c in MODEL_COLS if c in out.columns]
    out = out[cols].copy()
    out["is_claim"] = out["is_claim"].astype(int)
    return out


def _meta_single(df: pd.DataFrame) -> SingleTableMetadata:
    meta = SingleTableMetadata()
    meta.detect_from_dataframe(df)
    # ключи не должны моделироваться как непрерывные PII-поля
    for c in ("policy_id", "client_id", "agent_id"):
        if c in df.columns:
            meta.update_column(c, sdtype="id")
    if "is_claim" in df.columns:
        meta.update_column("is_claim", sdtype="categorical")
    return meta


def fit_gaussian(df: pd.DataFrame, seed: int = 42) -> tuple[GaussianCopulaSynthesizer, float]:
    meta = _meta_single(df)
    syn = GaussianCopulaSynthesizer(meta, default_distribution="beta")
    t0 = time.perf_counter()
    syn.fit(df)
    return syn, time.perf_counter() - t0


def fit_ctgan(df: pd.DataFrame, epochs: int = 40, batch_size: int = 500, seed: int = 42) -> tuple[CTGANSynthesizer, float]:
    # pac=10: длина последнего батча должна делиться на 10
    pac = 10
    batch_size = max(pac, (batch_size // pac) * pac)
    n = (len(df) // batch_size) * batch_size
    if n < batch_size:
        n = (len(df) // pac) * pac
        batch_size = pac
    data = df.iloc[:n].copy()
    meta = _meta_single(data)
    syn = CTGANSynthesizer(meta, epochs=epochs, batch_size=batch_size, verbose=False)
    t0 = time.perf_counter()
    syn.fit(data)
    return syn, time.perf_counter() - t0


def sample(syn, n: int) -> pd.DataFrame:
    return syn.sample(num_rows=n)


def fit_hma(tables: dict[str, pd.DataFrame]) -> tuple[HMASynthesizer, float]:
    """Мультитабличный синтез. В SDV 1.38.3 community HMA отклоняет цепочку из 3 таблиц
    как «depth > 2», поэтому сохраняем главную связь clients-policies."""
    slim = {
        "clients": tables["clients"][["client_id", "birth_year", "gender", "region"]],
        "policies": tables["policies"][["policy_id", "client_id", "product",
                                       "start_year", "premium", "coverage_limit", "status", "is_claim"]],
    }
    meta = MultiTableMetadata()
    meta.detect_from_dataframes(slim)
    syn = HMASynthesizer(meta)
    t0 = time.perf_counter()
    syn.fit(slim)
    return syn, time.perf_counter() - t0



def pii_overlap(synthetic: pd.DataFrame, real: pd.DataFrame, cols: list[str]) -> int:
    n = 0
    for c in cols:
        if c not in synthetic.columns or c not in real.columns:
            continue
        real_set = set(real[c].astype(str).str.strip()) - {"", "nan"}
        syn_set = set(synthetic[c].astype(str).str.strip())
        n += len(real_set & syn_set)
    return n
