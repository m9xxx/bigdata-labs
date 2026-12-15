"""SDMetrics, TSTR, DCR/NNDR, Anonymeter, гейты приёмки."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression

from sdmetrics.reports.single_table import QualityReport

from anonymeter.evaluators import InferenceEvaluator, LinkabilityEvaluator, SinglingOutEvaluator


FEATURE_NUM = ["premium", "coverage_limit", "start_year", "birth_year", "age", "male_auto"]
FEATURE_CAT = ["product", "status", "gender", "region"]
TARGET = "is_claim"


def _xy(df: pd.DataFrame):
    cols = [c for c in FEATURE_NUM + FEATURE_CAT if c in df.columns]
    return df[cols], df[TARGET].astype(int)


def _model(columns):
    num = [c for c in FEATURE_NUM if c in columns]
    cat = [c for c in FEATURE_CAT if c in columns]
    transformers = []
    if num:
        transformers.append(("num", StandardScaler(), num))
    if cat:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore"), cat))
    return Pipeline([
        ("prep", ColumnTransformer(transformers)),
        ("clf", LogisticRegression(max_iter=400, random_state=42)),
    ])


def tstr(real: pd.DataFrame, syn: pd.DataFrame, seed: int = 42) -> dict:
    r_train, r_test = train_test_split(real, test_size=0.3, random_state=seed, stratify=real[TARGET])
    # общие колонки, чтобы MWEM-срез без чисел тоже считался
    cols = [c for c in FEATURE_NUM + FEATURE_CAT if c in real.columns and c in syn.columns]
    def xy(df):
        return df[cols], df[TARGET].astype(int)
    Xtr, ytr = xy(r_train)
    Xte, yte = xy(r_test)
    base = _model(cols); base.fit(Xtr, ytr)
    auc_base = float(roc_auc_score(yte, base.predict_proba(Xte)[:, 1]))
    Xs, ys = xy(syn)
    tstr_m = _model(cols); tstr_m.fit(Xs, ys)
    auc_tstr = float(roc_auc_score(yte, tstr_m.predict_proba(Xte)[:, 1]))
    return {
        "auc_baseline": auc_base,
        "auc_tstr": auc_tstr,
        "tstr_ratio": auc_tstr / max(auc_base, 1e-6),
        "n_train": int(len(r_train)),
        "n_test": int(len(r_test)),
        "n_syn": int(len(syn)),
    }


def fidelity_report(real: pd.DataFrame, syn: pd.DataFrame) -> dict:
    cols = [c for c in FEATURE_NUM + FEATURE_CAT + [TARGET] if c in real.columns]
    real_s, syn_s = real[cols].copy(), syn[cols].copy()
    meta = {
        "columns": {
            **{c: {"sdtype": "numerical"} for c in FEATURE_NUM if c in cols},
            **{c: {"sdtype": "categorical"} for c in FEATURE_CAT + [TARGET] if c in cols},
        }
    }
    report = QualityReport()
    report.generate(real_s, syn_s, meta, verbose=False)
    overall = report.get_score()
    props = report.get_properties()
    return {"overall": float(overall), "properties": props.to_dict(orient="records") if hasattr(props, "to_dict") else props}


def dcr_nndr(real: pd.DataFrame, syn: pd.DataFrame, holdout: pd.DataFrame | None = None) -> dict:
    """DCR: расстояние синтеза до ближайшего реального; NNDR: отношение 1-го ко 2-му соседу."""
    cols = [c for c in FEATURE_NUM if c in real.columns]
    scaler = StandardScaler().fit(real[cols])
    R = scaler.transform(real[cols])
    S = scaler.transform(syn[cols])
    nn = NearestNeighbors(n_neighbors=2, metric="euclidean").fit(R)
    dist, _ = nn.kneighbors(S, n_neighbors=2)
    dcr = dist[:, 0]
    nndr = dist[:, 0] / np.clip(dist[:, 1], 1e-9, None)
    out = {
        "dcr_mean": float(dcr.mean()),
        "dcr_median": float(np.median(dcr)),
        "dcr_p5": float(np.percentile(dcr, 5)),
        "nndr_mean": float(nndr.mean()),
        "nndr_median": float(np.median(nndr)),
        "share_dcr_zero": float((dcr < 1e-9).mean()),
    }
    if holdout is not None and len(holdout):
        H = scaler.transform(holdout[cols])
        nn_h = NearestNeighbors(n_neighbors=1, metric="euclidean").fit(H)
        d_hold = nn_h.kneighbors(S, n_neighbors=1)[0][:, 0]
        out["dcr_to_holdout_median"] = float(np.median(d_hold))
    return out


def anonymeter_attacks(real: pd.DataFrame, syn: pd.DataFrame, seed: int = 42) -> dict:
    # небольшой control из real
    aux = [c for c in ["birth_year", "gender", "region", "product"] if c in real.columns]
    secret = "is_claim"
    mid = len(real) // 2
    orig = real.iloc[:mid].reset_index(drop=True)
    ctrl = real.iloc[mid:].reset_index(drop=True)
    syn_s = syn.reset_index(drop=True)
    results = {}
    try:
        so = SinglingOutEvaluator(ori=orig, syn=syn_s, control=ctrl, n_attacks=min(200, len(syn_s)))
        so.evaluate(mode="univariate")
        risk, ctrl_r = so.risk(), so.risk(baseline=True)
        results["singling_out"] = {"risk": float(risk.value), "ci": [float(x) for x in risk.ci],
                                   "control": float(ctrl_r.value), "control_ci": [float(x) for x in ctrl_r.ci]}
    except Exception as e:
        results["singling_out"] = {"error": str(e)}
    try:
        link = LinkabilityEvaluator(ori=orig, syn=syn_s, control=ctrl,
                                    n_attacks=min(200, len(syn_s)),
                                    aux_cols=aux, n_neighbors=10)
        link.evaluate()
        risk, ctrl_r = link.risk(), link.risk(baseline=True)
        results["linkability"] = {"risk": float(risk.value), "ci": [float(x) for x in risk.ci],
                                  "control": float(ctrl_r.value), "control_ci": [float(x) for x in ctrl_r.ci]}
    except Exception as e:
        results["linkability"] = {"error": str(e)}
    try:
        inf = InferenceEvaluator(ori=orig, syn=syn_s, control=ctrl,
                                 n_attacks=min(200, len(syn_s)),
                                 aux_cols=aux, secret=secret)
        inf.evaluate()
        risk, ctrl_r = inf.risk(), inf.risk(baseline=True)
        results["inference"] = {"risk": float(risk.value), "ci": [float(x) for x in risk.ci],
                                "control": float(ctrl_r.value), "control_ci": [float(x) for x in ctrl_r.ci]}
    except Exception as e:
        results["inference"] = {"error": str(e)}
    return results


def fairness_gap(real: pd.DataFrame, syn: pd.DataFrame, col: str = "gender") -> dict:
    def rate(df):
        return df.groupby(col)[TARGET].mean().to_dict()
    r, s = rate(real), rate(syn)
    keys = set(r) | set(s)
    gaps = {k: abs(float(s.get(k, 0)) - float(r.get(k, 0))) for k in keys}
    return {"real_rates": {str(k): float(v) for k, v in r.items()},
            "syn_rates": {str(k): float(v) for k, v in s.items()},
            "max_abs_gap": float(max(gaps.values()) if gaps else 0.0)}


def completeness(real: pd.DataFrame, syn: pd.DataFrame) -> dict:
    products_ok = set(real["product"].unique()) <= set(syn["product"].unique())
    claims_ok = int(syn[TARGET].sum()) > 0
    gender_ok = set(real["gender"].unique()) <= set(syn["gender"].unique())
    return {"products_ok": bool(products_ok), "has_claims": bool(claims_ok),
            "gender_ok": bool(gender_ok), "passed": bool(products_ok and claims_ok and gender_ok)}
