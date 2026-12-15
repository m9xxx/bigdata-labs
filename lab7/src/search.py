"""Top-k поиск в LanceDB с табличным фильтром и оценкой релевантности."""
from __future__ import annotations

import time

import lancedb
import numpy as np
import pandas as pd
import pyarrow as pa

from config import LANCEDB_DIR


def build_table(df: pd.DataFrame, emb: np.ndarray, name: str = "clips"):
    LANCEDB_DIR.mkdir(parents=True, exist_ok=True)
    db = lancedb.connect(str(LANCEDB_DIR))
    dim = emb.shape[1]
    rows = []
    for i, row in df.reset_index(drop=True).iterrows():
        rows.append({
            "item_id": int(row["item_id_int"]),
            "clip_id": str(row["item_id"]),
            "is_question": int(row["is_question"]),
            "has_q_word": int(row["has_q_word"]),
            "text": str(row["text"]),
            "vector": emb[i].astype("float32").tolist(),
        })
    schema = pa.schema([
        ("item_id", pa.int64()),
        ("clip_id", pa.string()),
        ("is_question", pa.int64()),
        ("has_q_word", pa.int64()),
        ("text", pa.string()),
        ("vector", pa.list_(pa.float32(), dim)),
    ])
    table = db.create_table(name, data=rows, schema=schema, mode="overwrite")
    return table


def search(table, query_vec: np.ndarray, k: int = 10, where: str | None = None) -> pd.DataFrame:
    q = query_vec.astype("float32").reshape(-1)
    req = table.search(q)
    if where:
        req = req.where(where, prefilter=True)
    return req.limit(k).to_pandas()


def precision_at_k(hits: pd.DataFrame, relevant_ids: set[int]) -> float:
    if hits.empty:
        return 0.0
    return float(hits["item_id"].isin(relevant_ids).mean())


def brute_recall(query_vec, emb, labels, k=10, mask=None) -> tuple[list[int], float]:
    q = query_vec / max(np.linalg.norm(query_vec), 1e-9)
    sims = emb @ q
    if mask is not None:
        sims = np.where(mask, sims, -1e9)
    idx = np.argsort(-sims)[:k]
    return idx.tolist(), float(sims[idx].mean()) if len(idx) else 0.0


def latency(table, queries: np.ndarray, k=10, where=None, n=40) -> dict:
    times = []
    for i in range(min(n, len(queries))):
        t0 = time.perf_counter()
        search(table, queries[i], k=k, where=where)
        times.append((time.perf_counter() - t0) * 1000)
    arr = np.array(times)
    return {"n": len(arr), "p50": float(np.median(arr)), "p95": float(np.percentile(arr, 95)), "mean": float(arr.mean())}
