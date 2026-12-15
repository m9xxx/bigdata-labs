#!/usr/bin/env python3
"""Обучает модель риска повторной госпитализации и экспортирует ONNX."""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import ARTIFACT_DIR, MODEL_PATH, RISK_COLS, METRICS_PATH
from pipeline.features import build_risk_table, split_time


def main() -> dict:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    risk = build_risk_table()
    tr, va, te = split_time(risk)
    model = GradientBoostingClassifier(
        n_estimators=80, max_depth=3, learning_rate=0.08, random_state=42,
    )
    model.fit(tr[RISK_COLS], tr["early_readmit"])
    def ev(df, name):
        p = model.predict_proba(df[RISK_COLS])[:, 1]
        return {
            f"{name}_auc": float(roc_auc_score(df["early_readmit"], p)),
            f"{name}_ap": float(average_precision_score(df["early_readmit"], p)),
            f"{name}_n": int(len(df)),
        }
    stats = {}
    stats.update(ev(va, "val"))
    stats.update(ev(te, "test"))
    # порог с FPR около 1% на валидации (требование сценария-аналога fraud)
    p_va = model.predict_proba(va[RISK_COLS])[:, 1]
    fpr, tpr, thr = roc_curve(va["early_readmit"], p_va)
    idx = int(np.argmin(np.abs(fpr - 0.01)))
    threshold = float(thr[idx])
    stats["alert_threshold"] = threshold
    stats["val_fpr_at_thr"] = float(fpr[idx])
    stats["val_tpr_at_thr"] = float(tpr[idx])
    p_te = model.predict_proba(te[RISK_COLS])[:, 1]
    pred = p_te >= threshold
    y = te["early_readmit"].to_numpy()
    fp = int(((pred) & (y == 0)).sum())
    tn = int(((~pred) & (y == 0)).sum())
    stats["test_fpr_at_thr"] = fp / max(fp + tn, 1)
    onx = convert_sklearn(
        model,
        initial_types=[("features", FloatTensorType([None, len(RISK_COLS)]))],
        target_opset=15,
        options={id(model): {"zipmap": False}},
    )
    MODEL_PATH.write_bytes(onx.SerializeToString())
    (ARTIFACT_DIR / "model_meta.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"model": str(MODEL_PATH), **stats}, ensure_ascii=False, indent=2))
    return stats


if __name__ == "__main__":
    main()
