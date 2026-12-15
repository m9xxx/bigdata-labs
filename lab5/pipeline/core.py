from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from config import (
    ALLOWED_LATENESS_SEC, ARTIFACT_DIR, CHECKPOINT_DIR, MODEL_PATH,
    REQUIRED_LATENCY_MS, RISK_COLS, TOPIC_DLQ, WINDOW_SEC,
)
from pipeline.store import FeatureStore


def psi(a: np.ndarray, b: np.ndarray, bins: int = 10) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    qs = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(a, qs))
    if len(edges) < 3:
        return 0.0
    ca, _ = np.histogram(a, bins=edges)
    cb, _ = np.histogram(b, bins=edges)
    pa = np.clip(ca / max(ca.sum(), 1), 1e-6, 1)
    pb = np.clip(cb / max(cb.sum(), 1), 1e-6, 1)
    return float(np.sum((pa - pb) * np.log(pa / pb)))


class OnnxScorer:
    def __init__(self, path: Path = MODEL_PATH):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        out = self.sess.get_outputs()
        # обычно label + probabilities
        self.prob_name = out[-1].name
        self.is_map = out[-1].type.startswith("seq") or "map" in str(out[-1].type).lower()

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        raw = self.sess.run([self.prob_name], {self.input_name: X})[0]
        if isinstance(raw[0], dict):
            return np.array([float(r.get(1, r.get(1.0, 0.0))) for r in raw], dtype=float)
        arr = np.asarray(raw)
        if arr.ndim == 2 and arr.shape[1] == 2:
            return arr[:, 1].astype(float)
        return arr.reshape(-1).astype(float)


@dataclass
class LatencyTracker:
    values: list[float] = field(default_factory=list)

    def add(self, ms: float) -> None:
        self.values.append(float(ms))

    def summary(self) -> dict:
        arr = np.array(self.values, dtype=float)
        if len(arr) == 0:
            return {"n": 0, "p50": None, "p95": None, "p99": None}
        return {
            "n": int(len(arr)),
            "p50": float(np.percentile(arr, 50)),
            "p95": float(np.percentile(arr, 95)),
            "p99": float(np.percentile(arr, 99)),
            "mean": float(arr.mean()),
            "max": float(arr.max()),
        }


class StreamProcessor:
    """Event-time обработка с watermark, late data, чекпоинтами и ONNX-инференсом."""

    def __init__(self, scorer: OnnxScorer | None = None, store: FeatureStore | None = None,
                 allowed_lateness_sec: int = ALLOWED_LATENESS_SEC):
        self.scorer = scorer or OnnxScorer()
        self.store = store or FeatureStore()
        self.allowed_lateness_sec = allowed_lateness_sec
        self.max_event_ts = 0.0
        self.processed_ids: set[int] = set()
        self.outputs: list[dict] = []
        self.late_handled: list[dict] = []
        self.dlq: list[dict] = []
        self.windows: dict[int, int] = {}
        self.e2e = LatencyTracker()
        self.infer = LatencyTracker()
        self.checkpoint_durations: list[float] = []
        self.feature_log = {c: [] for c in RISK_COLS}

    @property
    def watermark(self) -> float:
        if self.max_event_ts <= 0:
            return 0.0
        return self.max_event_ts - self.allowed_lateness_sec

    def process(self, event: dict) -> dict | None:
        eid = int(event["entity_id"])
        if eid in self.processed_ids:
            return None  # exactly-once
        event_ts = float(event["event_ts"])
        produce_ts = float(event.get("produce_ts", time.time()))
        ingest_ts = time.time()
        late_by = max(0.0, ingest_ts - event_ts) if event.get("sim_ingest_ts") is None else max(
            0.0, float(event["sim_ingest_ts"]) - event_ts
        )
        # Для детерминированных тестов используем sim_ingest_ts как "сейчас"
        now = float(event["sim_ingest_ts"]) if event.get("sim_ingest_ts") is not None else ingest_ts
        if event_ts > self.max_event_ts:
            self.max_event_ts = event_ts
        wm = self.max_event_ts - self.allowed_lateness_sec
        is_late = event_ts < self.max_event_ts and (now - event_ts) > 1e-6 and event_ts < now
        # late относительно watermark
        if event_ts < wm:
            self.dlq.append({**event, "reason": "too_late", "watermark": wm})
            return None
        feats = event.get("features")
        if feats is None:
            feats = self.store.get_features(eid)
        if feats is None:
            self.dlq.append({**event, "reason": "missing_features"})
            return None
        vec = np.array([float(feats[c]) for c in RISK_COLS], dtype=np.float32)
        t0 = time.perf_counter()
        proba = float(self.scorer.predict_proba(vec)[0])
        t1 = time.perf_counter()
        infer_ms = (t1 - t0) * 1000
        self.infer.add(infer_ms)
        e2e_ms = (time.perf_counter() - event.get("_t_start", t0)) * 1000
        # end-to-end: от момента "отправки" (produce) до предикта; в симуляции это infer + lookup
        if event.get("produce_mono") is not None:
            e2e_ms = (time.perf_counter() - float(event["produce_mono"])) * 1000
        else:
            e2e_ms = infer_ms  # минимум
        self.e2e.add(e2e_ms)
        win = int(event_ts // WINDOW_SEC)
        self.windows[win] = self.windows.get(win, 0) + 1
        rec = {
            "entity_id": eid,
            "event_ts": event_ts,
            "risk": proba,
            "alert": int(proba >= float(event.get("threshold", 0.5))),
            "late": bool(is_late or event.get("is_late", False)),
            "late_by_sec": late_by,
            "infer_ms": infer_ms,
            "e2e_ms": e2e_ms,
            "window": win,
        }
        self.outputs.append(rec)
        self.processed_ids.add(eid)
        if rec["late"] or event.get("is_late"):
            self.late_handled.append(rec)
        for c in RISK_COLS:
            self.feature_log[c].append(float(feats[c]))
        return rec

    def checkpoint(self, path: Path | None = None) -> Path:
        CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
        path = path or (CHECKPOINT_DIR / "state.json")
        t0 = time.perf_counter()
        payload = {
            "processed_ids": sorted(self.processed_ids),
            "max_event_ts": self.max_event_ts,
            "windows": {str(k): v for k, v in self.windows.items()},
            "outputs": self.outputs,
            "dlq": self.dlq,
            "late_handled_ids": [r["entity_id"] for r in self.late_handled],
        }
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
        self.checkpoint_durations.append(time.perf_counter() - t0)
        return path

    def restore(self, path: Path | None = None) -> None:
        path = path or (CHECKPOINT_DIR / "state.json")
        data = json.loads(path.read_text(encoding="utf-8"))
        self.processed_ids = set(data["processed_ids"])
        self.max_event_ts = float(data["max_event_ts"])
        self.windows = {int(k): v for k, v in data["windows"].items()}
        self.outputs = list(data["outputs"])
        self.dlq = list(data["dlq"])
        self.late_handled = [{"entity_id": i} for i in data.get("late_handled_ids", [])]

    def drift_score(self) -> float:
        scores = []
        for c, vals in self.feature_log.items():
            if len(vals) < 40:
                continue
            mid = len(vals) // 2
            scores.append(psi(np.array(vals[:mid]), np.array(vals[mid:])))
        return float(np.mean(scores)) if scores else 0.0
