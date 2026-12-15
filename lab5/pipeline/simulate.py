"""Прогон потока поступлений без Kafka: watermark, late data, чекпоинты, ONNX."""
from __future__ import annotations
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    ARTIFACT_DIR, ALLOWED_LATENESS_SEC, METRICS_PATH, REQUIRED_LATENCY_MS,
    RISK_COLS, REPORT_DIR,
)
from pipeline.core import StreamProcessor, OnnxScorer
from pipeline.features import build_risk_table, split_time
from pipeline.store import FeatureStore


def build_events(n: int = 2500, n_late: int = 80, n_too_late: int = 20, seed: int = 202406):
    risk = build_risk_table()
    tr, va, te = split_time(risk)
    # берём тестовый год, перемешиваем
    df = te.sample(n=min(n, len(te)), random_state=seed).reset_index(drop=True)
    meta = json.loads((ARTIFACT_DIR / "model_meta.json").read_text(encoding="utf-8"))
    threshold = float(meta.get("alert_threshold", 0.5))
    rng = np.random.default_rng(seed)
    # базовая линия времени симуляции
    t0 = 1_700_000_000.0
    events = []
    expected_late_ids = []
    too_late_ids = []
    for i, row in df.iterrows():
        event_ts = t0 + i * 0.05  # ~20 событий/сек в event time
        ev = {
            "entity_id": int(row["entity_id"]),
            "event_ts": event_ts,
            "sim_ingest_ts": event_ts,  # вовремя
            "is_late": False,
            "features": {c: float(row[c]) for c in RISK_COLS},
            "threshold": threshold,
            "y": int(row["early_readmit"]),
        }
        events.append(ev)
    # late, но в пределах allowed lateness (60-240 сек)
    late_idx = rng.choice(len(events), size=n_late, replace=False)
    for j, idx in enumerate(late_idx):
        delay = 60 + (j % 180)
        events[idx]["sim_ingest_ts"] = events[idx]["event_ts"] + delay
        events[idx]["is_late"] = True
        expected_late_ids.append(events[idx]["entity_id"])
    # слишком поздние: event_ts сильно позади max, больше allowed
    # добавим отдельные события с ранним event_ts, которые придут в конце
    extra_src = te.sample(n=n_too_late, random_state=seed + 1)
    last_ts = t0 + (len(df) - 1) * 0.05
    for k, (_, row) in enumerate(extra_src.iterrows()):
        ev = {
            "entity_id": int(row["entity_id"]) + 10_000_000 + k,  # уникальный id
            "event_ts": last_ts - ALLOWED_LATENESS_SEC - 30 - k,
            "sim_ingest_ts": last_ts + 1 + k,
            "is_late": True,
            "too_late": True,
            "features": {c: float(row[c]) for c in RISK_COLS},
            "threshold": threshold,
            "y": int(row["early_readmit"]),
        }
        too_late_ids.append(ev["entity_id"])
        events.append(ev)
    # сортировка по времени "поступления" (out-of-order)
    events.sort(key=lambda e: e["sim_ingest_ts"])
    store_rows = []
    for ev in events:
        store_rows.append({"entity_id": ev["entity_id"], **ev["features"]})
    return events, expected_late_ids, too_late_ids, store_rows, threshold


def run_pipeline(n: int = 2500) -> dict:
    events, expected_late, too_late, store_rows, threshold = build_events(n=n)
    store = FeatureStore()
    store.preload(store_rows)
    proc = StreamProcessor(store=store)
    for ev in events:
        ev["produce_mono"] = time.perf_counter()
        proc.process(ev)
    ckpt = proc.checkpoint()
    ckpt_sec = float(np.mean(proc.checkpoint_durations)) if proc.checkpoint_durations else 0.0
    # exactly-once: повторная подача после restore не должна задвоить выходы
    n_out = len(proc.outputs)
    proc2 = StreamProcessor(store=store)
    proc2.restore(ckpt)
    for ev in events:
        ev["produce_mono"] = time.perf_counter()
        proc2.process(ev)
    unique_ok = len(proc2.outputs) == n_out == len(set(r["entity_id"] for r in proc2.outputs))
    late_ids = set(expected_late)
    handled_ids = set(r["entity_id"] for r in proc.late_handled if r.get("entity_id") in late_ids or True)
    # late_handled после restore может быть урезан; считаем по первому прогону
    handled_late = [r for r in proc.outputs if r["entity_id"] in late_ids]
    late_ok = len(handled_late) == len(late_ids)
    dlq_too_late = [d for d in proc.dlq if d.get("entity_id") in set(too_late)]
    infer = proc.infer.summary()
    e2e = proc.e2e.summary()
    # FPR на обработанных
    y = {e["entity_id"]: e["y"] for e in events}
    alerts = np.array([r["alert"] for r in proc.outputs])
    truths = np.array([y.get(r["entity_id"], 0) for r in proc.outputs])
    fp = int(((alerts == 1) & (truths == 0)).sum())
    tn = int(((alerts == 0) & (truths == 0)).sum())
    fpr = fp / max(fp + tn, 1)
    metrics = {
        "REQUIRED_LATENCY": REQUIRED_LATENCY_MS,
        "MEASURED_P99_LATENCY": e2e["p99"],
        "MEASURED_P99_INFER": infer["p99"],
        "MEASURED_P50_LATENCY": e2e["p50"],
        "MEASURED_P95_LATENCY": e2e["p95"],
        "LATE_DATA_HANDLED": int(late_ok and len(dlq_too_late) == len(too_late)),
        "LATE_EXPECTED": len(late_ids),
        "LATE_COUNTED": len(handled_late),
        "TOO_LATE_EXPECTED": len(too_late),
        "TOO_LATE_DLQ": len(dlq_too_late),
        "CHECKPOINT_DURATION_SEC": ckpt_sec,
        "DATA_DRIFT_SCORE": proc.drift_score(),
        "EXACTLY_ONCE_OK": bool(unique_ok),
        "N_OUTPUTS": n_out,
        "N_DLQ": len(proc.dlq),
        "ALERT_THRESHOLD": threshold,
        "STREAM_FPR": fpr,
        "INFER": infer,
        "E2E": e2e,
    }
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    # небольшой график латентности
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(proc.e2e.values, bins=40, color="#2a6f97")
        ax.axvline(REQUIRED_LATENCY_MS, color="red", linestyle="--", label=f"p99 SLA {REQUIRED_LATENCY_MS} мс")
        ax.set_xlabel("end-to-end, мс")
        ax.set_ylabel("события")
        ax.legend()
        fig.tight_layout()
        fig.savefig(REPORT_DIR / "latency_hist.png", dpi=120)
        plt.close(fig)
    except Exception as exc:
        metrics["plot_error"] = str(exc)
        METRICS_PATH.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics
