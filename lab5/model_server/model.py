#!/usr/bin/env python3
"""FastAPI-сервер ONNX-модели риска повторной госпитализации."""
from __future__ import annotations
import os
import sys
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import MODEL_PATH, RISK_COLS, ARTIFACT_DIR
from pipeline.core import OnnxScorer

META = ARTIFACT_DIR / "model_meta.json"
THRESHOLD = 0.5
if META.exists():
    import json
    THRESHOLD = float(json.loads(META.read_text(encoding="utf-8")).get("alert_threshold", 0.5))

app = FastAPI(title="Readmission risk model server")
SCORER = None
INFER = Histogram("model_infer_seconds", "Inference latency seconds")
REQS = Counter("model_predict_total", "Predict requests", ["status"])


def get_scorer() -> OnnxScorer:
    global SCORER
    if SCORER is None:
        path = Path(os.environ.get("MODEL_PATH", MODEL_PATH))
        SCORER = OnnxScorer(path)
    return SCORER


class PredictIn(BaseModel):
    entity_id: int | None = None
    features: dict[str, float]


class PredictOut(BaseModel):
    entity_id: int | None
    risk: float
    alert: int
    infer_ms: float


@app.get("/health")
def health():
    ok = Path(os.environ.get("MODEL_PATH", MODEL_PATH)).exists()
    return {"ok": ok, "threshold": THRESHOLD}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict", response_model=PredictOut)
def predict(body: PredictIn):
    try:
        vec = np.array([float(body.features[c]) for c in RISK_COLS], dtype=np.float32)
    except KeyError as exc:
        REQS.labels("bad").inc()
        raise HTTPException(400, f"нет признака {exc}") from exc
    t0 = time.perf_counter()
    with INFER.time():
        risk = float(get_scorer().predict_proba(vec)[0])
    infer_ms = (time.perf_counter() - t0) * 1000
    REQS.labels("ok").inc()
    return PredictOut(entity_id=body.entity_id, risk=risk, alert=int(risk >= THRESHOLD), infer_ms=infer_ms)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
