from __future__ import annotations
from typing import Any
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from data_prep import RISK_COLS
from training.shap_interpret import row_reasons

app = FastAPI(title="Readmission risk API", version="1.0")
STATE: dict[str, Any] = {"model": None, "feature_lookup": None, "explainer": None, "background": None}

class PredictRequest(BaseModel):
    zone_id: int = Field(..., description="encounter_id / entity_id")
    features: dict[str, float] | None = None
    explain: bool = False

class PredictResponse(BaseModel):
    zone_id: int
    risk: float
    reasons: list[dict] = []
    source: str

def _row(zone_id: int):
    df = STATE.get("feature_lookup")
    if df is None or df.empty:
        raise HTTPException(status_code=503, detail="feature store не загружен")
    sub = df[df["entity_id"] == int(zone_id)]
    if sub.empty:
        raise HTTPException(status_code=404, detail=f"нет фич для entity_id={zone_id}")
    return sub.sort_values("event_timestamp").iloc[-1]

def predict_one(zone_id: int, features: dict | None = None, explain: bool = False) -> PredictResponse:
    model = STATE.get("model")
    if model is None:
        raise HTTPException(status_code=503, detail="модель не загружена")
    if features is None:
        row = _row(zone_id); source = "feature_store"
        frame = pd.DataFrame([row])
    else:
        source = "payload"
        data = {c: features.get(c, 0) for c in RISK_COLS}
        frame = pd.DataFrame([data])
    X = frame[RISK_COLS]
    try:
        if hasattr(model, "predict_proba"):
            risk = float(model.predict_proba(X)[0][1])
        else:
            risk = float(np.clip(model.predict(X)[0], 0, 1))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"ошибка инференса: {exc}") from exc
    reasons = []
    if explain and STATE.get("explainer") is not None:
        sv = STATE["explainer"].shap_values(X)
        if isinstance(sv, list):
            sv = sv[1] if len(sv) > 1 else sv[0]
        reasons = row_reasons(np.asarray(sv)[0], RISK_COLS, k=3)
    return PredictResponse(zone_id=int(zone_id), risk=risk, reasons=reasons, source=source)

@app.get("/health")
def health():
    n = int(STATE["feature_lookup"]["entity_id"].nunique()) if STATE.get("feature_lookup") is not None else 0
    return {"ok": STATE.get("model") is not None, "entities": n}

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    return predict_one(req.zone_id, req.features, req.explain)

def canary_decide(old_mape: float, new_mape: float, traffic_percent: float = 5.0) -> dict:
    improved = new_mape <= old_mape * 1.01
    return {"traffic_percent": traffic_percent, "old_mape": old_mape, "new_mape": new_mape,
            "promote": bool(improved), "action": "promote" if improved else "rollback"}

def shadow_compare(old_pred, new_pred) -> dict:
    old_pred = np.asarray(old_pred, dtype=float); new_pred = np.asarray(new_pred, dtype=float)
    return {"mean_abs_diff": float(np.mean(np.abs(old_pred - new_pred))),
            "p95_abs_diff": float(np.percentile(np.abs(old_pred - new_pred), 95)), "n": int(len(old_pred))}
