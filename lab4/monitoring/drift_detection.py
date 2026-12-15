"""Мониторинг данных (PSI, KS) и качества модели. Порог 0.2 / 0.3."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from config import DRIFT_ALERT, DRIFT_HARD, REPORT_DIR
from training.metrics_util import mape, wmape


def _psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected = expected[np.isfinite(expected)]
    actual = actual[np.isfinite(actual)]
    if len(expected) < 10 or len(actual) < 10:
        return 0.0
    qs = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(expected, qs))
    if len(edges) < 3:
        return 0.0
    e_counts, _ = np.histogram(expected, bins=edges)
    a_counts, _ = np.histogram(actual, bins=edges)
    e = e_counts / max(e_counts.sum(), 1)
    a = a_counts / max(a_counts.sum(), 1)
    e = np.clip(e, 1e-6, None)
    a = np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def ks_pvalue(expected: np.ndarray, actual: np.ndarray) -> float:
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected = expected[np.isfinite(expected)]
    actual = actual[np.isfinite(actual)]
    if len(expected) < 10 or len(actual) < 10:
        return 1.0
    return float(stats.ks_2samp(expected, actual).pvalue)


def monitor_numeric(reference: pd.DataFrame, current: pd.DataFrame, cols: list[str]) -> dict:
    rows = []
    for c in cols:
        if c not in reference or c not in current:
            continue
        psi = _psi(reference[c].to_numpy(), current[c].to_numpy())
        p = ks_pvalue(reference[c].to_numpy(), current[c].to_numpy())
        miss_ref = float(reference[c].isna().mean())
        miss_cur = float(current[c].isna().mean())
        rows.append({
            "feature": c,
            "psi": psi,
            "ks_pvalue": p,
            "ks_drift": int(p < 0.01),
            "psi_drift": int(psi > 0.2),
            "missing_ref": miss_ref,
            "missing_cur": miss_cur,
            "mean_ref": float(np.nanmean(reference[c])),
            "mean_cur": float(np.nanmean(current[c])),
        })
    table = pd.DataFrame(rows)
    # drift_score: доля фич с PSI > 0.2 или средний нормализованный PSI
    if table.empty:
        score = 0.0
    else:
        score = float(np.clip(table["psi"].mean() / 0.25, 0, 2))  # 0.25 PSI ~ score 1
        # более интерпретируемо: доля «сдрейфовавших» фич, но не меньше среднего PSI
        share = float((table["psi_drift"] == 1).mean())
        score = float(max(share, table["psi"].mean()))
    return {
        "table": table,
        "drift_score": score,
        "n_drifted": int((table["psi_drift"] == 1).sum()) if not table.empty else 0,
        "alert": score > DRIFT_ALERT,
        "hard_fail": score >= DRIFT_HARD,
    }


def inject_drift(df: pd.DataFrame, cols: list[str], scale: float = 2.0) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c in out:
            out[c] = out[c] * scale + out[c].std() * 0.5
    return out


def monitor_model(y_true, pred, baseline_mape: float) -> dict:
    cur = mape(y_true, pred)
    # concept drift proxy: рост MAPE относительно валидации
    mape_drift = cur - baseline_mape
    pred_mean = float(np.mean(pred))
    true_mean = float(np.mean(y_true))
    return {
        "current_mape": cur,
        "baseline_mape": baseline_mape,
        "mape_drift": mape_drift,
        "pred_mean": pred_mean,
        "true_mean": true_mean,
        "retrain": bool(mape_drift > 0.05 or cur > 0.20),
    }


def write_drift_report(result: dict, path: Path | None = None) -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = path or (REPORT_DIR / "drift_report.json")
    payload = {
        "drift_score": result["drift_score"],
        "n_drifted": result["n_drifted"],
        "alert": result["alert"],
        "hard_fail": result["hard_fail"],
        "table": result["table"].to_dict(orient="records"),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
