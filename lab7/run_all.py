#!/usr/bin/env python3
"""С нуля: срез Common Voice ru → CLAP → три конфигурации → LanceDB."""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA

from config import ARTIFACT_DIR, DEVICE, N_SAMPLES, REPORT_DIR, TARGET, VARIANT
from src.data import extract_audio, load_catalog
from src.embed import ClapEncoder
from src.models import TAB_COLS, compare_three, split_idx
from src.search import brute_recall, build_table, latency, precision_at_k, search


def main():
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    t_prep0 = time.perf_counter()
    df = load_catalog(N_SAMPLES)
    clips = extract_audio(df)
    t_prep = time.perf_counter() - t_prep0
    print("catalog", df.shape, "questions", int(df[TARGET].sum()), "prep_s", round(t_prep, 2))

    enc = ClapEncoder(device=DEVICE)
    paths = [clips / n for n in df["mp3_name"]]
    emb, enc_s = enc.encode_audio(paths)
    norms = np.linalg.norm(emb, axis=1)
    assert np.allclose(norms, np.ones_like(norms), atol=1e-3), "эмбеддинги не нормированы!"
    print("emb", emb.shape, "encode_s", round(enc_s, 2), "device", enc.device)

    # join check
    tabular = df.drop(columns=[]).copy()
    emb_df = pd.DataFrame(emb, columns=[f"e_{i}" for i in range(emb.shape[1])])
    emb_df["item_id"] = df["item_id"].values
    merged = tabular.merge(emb_df, on="item_id", how="inner")
    assert len(merged) == len(tabular), "join потерял строки!"
    print("join ok", len(merged), "tab", len(TAB_COLS), "emb", emb.shape[1], "both", len(TAB_COLS) + emb.shape[1])

    # PCA
    xy = PCA(n_components=2, random_state=42).fit_transform(emb)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(xy[df[TARGET] == 0, 0], xy[df[TARGET] == 0, 1], s=12, alpha=0.6, label="не вопрос")
    ax.scatter(xy[df[TARGET] == 1, 0], xy[df[TARGET] == 1, 1], s=18, alpha=0.8, label="вопрос")
    ax.set_title("PCA эмбеддингов CLAP")
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "pca_clap.png", dpi=120)
    plt.close(fig)

    # nearest neighbors for a few queries
    rng = np.random.default_rng(42)
    nn_examples = []
    q_idx = df.index[df[TARGET] == 1].to_numpy()
    picks = rng.choice(q_idx, size=min(5, len(q_idx)), replace=False)
    sims = emb @ emb.T
    np.fill_diagonal(sims, -1)
    for i in picks:
        top = np.argsort(-sims[i])[:5]
        nn_examples.append({
            "query": df.loc[i, "text"],
            "query_is_q": int(df.loc[i, TARGET]),
            "neighbors": [{"text": df.loc[j, "text"], "is_q": int(df.loc[j, TARGET]), "cos": float(sims[i, j])} for j in top],
        })

    # text query
    text_q = ["это вопрос?", "вопросительное предложение", "обычное повествовательное предложение"]
    tvec = enc.encode_text(text_q)
    text_hits = []
    for name, vec in zip(text_q, tvec):
        idx, mean_s = brute_recall(vec, emb, df[TARGET].to_numpy(), k=10)
        share = float(df.loc[idx, TARGET].mean())
        text_hits.append({"query": name, "top10_question_share": share, "mean_sim": mean_s,
                          "examples": df.loc[idx, "text"].head(5).tolist()})

    # three configs, two seeds
    cmp = compare_three(df, emb, seeds=(42, 17))
    print(cmp)
    assert set(cmp["name"]) >= {"только таблица", "только аудио", "обе модальности"}
    pivot = cmp.groupby("name")[["roc_auc", "accuracy", "f1"]].mean()
    auc_tab = float(pivot.loc["только таблица", "roc_auc"])
    auc_img = float(pivot.loc["только аудио", "roc_auc"])
    auc_both = float(pivot.loc["обе модальности", "roc_auc"])
    gain = auc_both - max(auc_tab, auc_img)
    print(f"прирост мультимодальности: {gain:+.4f}")

    fig, ax = plt.subplots(figsize=(6, 4))
    pivot["roc_auc"].plot(kind="bar", ax=ax, color="#2a6f97")
    ax.set_ylabel("ROC-AUC (среднее по seed)")
    ax.set_ylim(0.5, 1.0)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "auc_three_configs.png", dpi=120)
    plt.close(fig)

    # LanceDB
    table = build_table(df, emb)
    # релевантность: для запроса-вопроса релевантны другие вопросы
    rel_q = set(df.loc[df[TARGET] == 1, "item_id_int"])
    precs_f, precs_n = [], []
    for i in picks:
        qid = int(df.loc[i, "item_id_int"])
        hits_n = search(table, emb[i], k=15)
        hits_f = search(table, emb[i], k=15, where="is_question = 1")
        hits_n = hits_n[hits_n["item_id"] != qid].head(10)
        hits_f = hits_f[hits_f["item_id"] != qid].head(10)
        precs_n.append(precision_at_k(hits_n, rel_q - {qid}))
        precs_f.append(precision_at_k(hits_f, rel_q - {qid}))
    lat_n = latency(table, emb[picks], k=10, where=None, n=min(40, len(df)))
    # для latency возьмём случайные векторы
    lat_n = latency(table, emb, k=10, where=None, n=40)
    lat_f = latency(table, emb, k=10, where="is_question = 1", n=40)
    # recall vs brute
    recs = []
    for i in picks:
        brute_idx, _ = brute_recall(emb[i], emb, df[TARGET].to_numpy(), k=10)
        lance_ids = search(table, emb[i], k=10)["item_id"].tolist()
        brute_ids = [int(df.loc[j, "item_id_int"]) for j in brute_idx]
        recs.append(len(set(lance_ids) & set(brute_ids)) / 10)
    print("P@10 no filter", float(np.mean(precs_n)), "with filter", float(np.mean(precs_f)))
    print("recall vs brute", float(np.mean(recs)), "lat", lat_n, lat_f)

    metrics = {
        "VARIANT": VARIANT, "N_SAMPLES": int(len(df)), "n_questions": int(df[TARGET].sum()),
        "prep_sec": t_prep, "encode_sec": enc_s, "device": str(enc.device),
        "emb_dim": int(emb.shape[1]), "join_ok": True, "norms_ok": True,
        "auc_tab": auc_tab, "auc_audio": auc_img, "auc_both": auc_both, "multimodal_gain": gain,
        "compare": cmp.to_dict(orient="records"),
        "nn_examples": nn_examples, "text_query": text_hits,
        "precision_at_10": {"no_filter": float(np.mean(precs_n)), "with_filter": float(np.mean(precs_f))},
        "recall_vs_brute": float(np.mean(recs)),
        "latency_ms": {"no_filter": lat_n, "with_filter": lat_f},
    }
    (ARTIFACT_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    df.to_csv(ARTIFACT_DIR / "catalog.csv", index=False)
    np.save(ARTIFACT_DIR / "embeddings.npy", emb)
    print("OK")
    return metrics


if __name__ == "__main__":
    main()
