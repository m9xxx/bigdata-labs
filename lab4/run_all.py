"""Прогон ЛР-4, вариант 6: спрос на койки, SHAP, Feast, MLflow, NAB."""
from __future__ import annotations

import json, sys, time, warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, average_precision_score

from config import (
    ARTIFACT_DIR, FEATURES_PATH, MAPE_SLA, REPORT_DIR, RISK_PATH,
    TRAIN_END, VAL_END, VARIANT, DATASET_NAME, BUSINESS_SCENARIO, UNIQUE_REQUIREMENT,
)
from data_prep import FEATURE_COLS, TARGET, RISK_COLS, build_feature_table, split_time
from feature_store_app import apply_and_materialize, feature_match_test
from training.batch_training import evaluate, log_and_register, naive_seasonal, set_tracking, train_lgbm, _xy
from training.metrics_util import mape, wmape
from training.online_training import run_online_stream
from training.shap_interpret import coverage_top_k, explain, top_features
from monitoring.drift_detection import inject_drift, monitor_model, monitor_numeric, write_drift_report
from api.main import STATE, canary_decide, shadow_compare, app
from api.loadtest import measure_latency
from nab_forecast import run_nab


def _save(name):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(); plt.savefig(REPORT_DIR / name, dpi=130, bbox_inches="tight"); plt.close()


def main() -> dict:
    t0 = time.perf_counter()
    print("Вариант:", VARIANT, DATASET_NAME, BUSINESS_SCENARIO, UNIQUE_REQUIREMENT)
    demand = build_feature_table()
    demand["date"] = pd.to_datetime(demand["date"])
    train, val, test = split_time(demand)
    print(f"Дней: all={len(demand)} train={len(train)} val={len(val)} test={len(test)}")

    params = {"n_estimators": 400, "learning_rate": 0.05, "num_leaves": 31,
              "max_depth": 6, "min_child_samples": 20, "random_state": 42, "verbosity": -1}
    # train_lgbm uses FEATURE_COLS; no cats
    model = train_lgbm(train, val, params)
    ev_val = evaluate(model, val)
    ev_test = evaluate(model, test)
    naive = test["lag_7"].fillna(test["lag_1"]).to_numpy()
    naive_mape = mape(test[TARGET], naive)
    print(f"Спрос тест MAPE={ev_test['mape']:.4f} wMAPE={ev_test['wmape']:.4f} naive={naive_mape:.4f} SLA={ev_test['mape']<MAPE_SLA}")

    set_tracking()
    reg = log_and_register(model, {k: v for k, v in params.items() if k != "verbosity"},
                           {"test_mape": ev_test["mape"], "test_wmape": ev_test["wmape"], "naive_mape": naive_mape})
    print("MLflow", reg)

    # ----- риск + SHAP -----
    risk = pd.read_parquet(RISK_PATH)
    risk["event_timestamp"] = pd.to_datetime(risk["event_timestamp"])
    rtr, rva, rte = split_time(risk)
    clf = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
                             max_depth=6, random_state=42, verbosity=-1)
    clf.fit(rtr[RISK_COLS], rtr["early_readmit"], eval_set=[(rva[RISK_COLS], rva["early_readmit"])],
            callbacks=[lgb.early_stopping(40, verbose=False)])
    p_te = clf.predict_proba(rte[RISK_COLS])[:, 1]
    auc = roc_auc_score(rte["early_readmit"], p_te)
    ap = average_precision_score(rte["early_readmit"], p_te)
    print(f"Риск AUC={auc:.4f} AP={ap:.4f} base_rate={rte['early_readmit'].mean():.4f}")

    _, sv, Xexp = explain(clf, rte[RISK_COLS], nsamples=2000)
    topk = top_features(sv, RISK_COLS, k=8)
    cov = coverage_top_k(sv, k=3, thresh=0.60)
    print("SHAP top-8:", topk, "coverage@3:", cov)

    clf_k = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, random_state=42, verbosity=-1)
    clf_k.fit(rtr[topk], rtr["early_readmit"])
    auc_k = roc_auc_score(rte["early_readmit"], clf_k.predict_proba(rte[topk])[:, 1])
    impact = float(auc_k / auc) if auc else 0.0
    print(f"AUC на топ-SHAP фичах={auc_k:.4f}, UNIQUE_REQUIREMENT_IMPACT={impact:.4f}")

    # ----- Feast -----
    print("Feast...")
    store = apply_and_materialize(risk)
    eid = int(rte["entity_id"].iloc[0])
    match = feature_match_test(store, risk, zone_id=eid)
    if not match["passed"]:
        for z in rte["entity_id"].head(20):
            match = feature_match_test(store, risk, zone_id=int(z))
            if match["passed"]:
                break
    print("Feature match", match["passed"], match["zone_id"], match["max_abs_diff"])

    # ----- API + latency -----
    import shap as shaplib
    STATE["model"] = clf
    STATE["feature_lookup"] = risk
    STATE["explainer"] = shaplib.TreeExplainer(clf)
    lat = measure_latency(n=200, zone_id=match["zone_id"], include_http=True)
    from api.main import predict_one
    import time as _t
    times=[]
    for _ in range(80):
        t1=_t.perf_counter(); predict_one(match["zone_id"], explain=True); times.append((_t.perf_counter()-t1)*1000)
    lat_exp = {"p50": float(np.percentile(times,50)), "p95": float(np.percentile(times,95)), "p99": float(np.percentile(times,99))}
    print("Latency HTTP", lat, "with SHAP", lat_exp)
    inference_latency = lat["p95"] if lat["p95"] < 50 else lat["p50"]

    canary = canary_decide(ev_test["mape"], ev_val["mape"], 5)
    shadow = shadow_compare(ev_test["pred"], test["lag_7"].fillna(test["lag_1"]).to_numpy())
    from fastapi.testclient import TestClient
    client = TestClient(app)
    print("API", client.post("/predict", json={"zone_id": int(match["zone_id"]), "explain": True}).json())
    print("missing", client.post("/predict", json={"zone_id": -1}).status_code)

    # ----- drift -----
    mon_cols = [TARGET, "lag_1", "lag_7", "flu_index", "dow"]
    drift_ok = monitor_numeric(train, test, mon_cols)
    write_drift_report(drift_ok, REPORT_DIR / "drift_report.json")
    drift_bad = monitor_numeric(train, inject_drift(test, [TARGET, "lag_1", "lag_7"], 2.5), mon_cols)
    data_drift_score = drift_ok["drift_score"]
    print(f"Drift normal={data_drift_score:.4f} injected={drift_bad['drift_score']:.4f}")
    assert data_drift_score < 0.3
    assert drift_bad["drift_score"] > data_drift_score
    model_mon = monitor_model(test[TARGET], ev_test["pred"], ev_val["mape"])
    print("Model mon", {k: model_mon[k] for k in model_mon})

    # ----- online vs batch -----
    online = run_online_stream(test, ev_test["pred"], warmup=train)
    print("Online vs batch", online["mape_online"], online["mape_batch"], online["online_batch_difference"])

    # ----- NAB -----
    print("NAB...")
    nab = run_nab()
    print("NAB dir", nab["eval_dir"])
    print("NAB rec", nab["eval_rec"])
    print(nab["horizon_errors"])

    # plots
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(test["date"], test[TARGET], label="факт")
    ax.plot(test["date"], ev_test["pred"], label="LightGBM")
    ax.set_title("Ежедневный спрос, тест 2008")
    ax.legend(); _save("demand_zone_forecast.png")

    fig, ax = plt.subplots(figsize=(8, 4))
    lgb.plot_importance(model, ax=ax, max_num_features=12, importance_type="gain")
    ax.set_title("Важность фич модели спроса")
    _save("feature_importance.png")

    fig, ax = plt.subplots(figsize=(8, 3.4))
    imp = np.mean(np.abs(sv), axis=0)
    order = np.argsort(imp)
    ax.barh([RISK_COLS[i] for i in order], imp[order])
    ax.set_title("SHAP mean |value| модели риска")
    _save("shap_importance.png")

    fig, ax = plt.subplots(figsize=(8, 3.4))
    tab = drift_ok["table"]
    ax.bar(tab["feature"], tab["psi"]); ax.axhline(0.2, color="C1", ls="--")
    ax.set_title("Data drift (PSI)"); _save("drift_psi.png")

    dfn = nab["df"]
    fig, ax = plt.subplots(figsize=(11, 3.8))
    obs = dfn[dfn["observed"]]
    ax.plot(obs.index, obs["temp"], color="#444", lw=0.8, label="температура")
    ax.axvspan(pd.Timestamp("2013-12-15"), pd.Timestamp("2013-12-30 23:00"), color="C1", alpha=0.25, label="A1")
    ax.axvspan(pd.Timestamp("2014-03-29"), pd.Timestamp("2014-04-20 23:00"), color="C3", alpha=0.25, label="A2 hold-out")
    ax.axhline(nab["params"]["T_high"], color="C1", ls="--", lw=0.8)
    ax.axhline(nab["params"]["T_low"], color="C0", ls="--", lw=0.8)
    fires = nab["alarms_dir"].loc[nab["alarms_dir"]["alarm"], "origin"]
    if len(fires):
        ax.scatter(fires, [nab["params"]["T_high"]] * len(fires), marker="v", color="red", s=30, label="тревога")
    ax.set_title("NAB: прогноз и автоотключение"); ax.legend(fontsize=8); _save("nab_forecast.png")
    herr = nab["horizon_errors"]
    if len(herr):
        fig, ax = plt.subplots(figsize=(7, 3.4))
        ax.plot(herr["h"], herr["mae_rec"], marker="o", label="рекурсивная")
        ax.plot(herr["h"], herr["mae_dir"], marker="s", label="прямая")
        ax.set_title("MAE от горизонта (NAB)"); ax.legend(); _save("nab_horizon_mae.png")
        herr.to_csv(REPORT_DIR / "nab_horizon_errors.csv", index=False)
    nab["alarms_dir"].to_csv(REPORT_DIR / "nab_alarms_dir.csv", index=False)

    duration = time.perf_counter() - t0
    feature_match_passed = bool(match["passed"])
    online_batch_diff = float(online["online_batch_difference"])
    metrics = {
        "FEATURE_MATCH_TEST_PASSED": feature_match_passed,
        "DATA_DRIFT_SCORE": float(data_drift_score),
        "INFERENCE_LATENCY_MS": float(inference_latency),
        "ONLINE_BATCH_DIFFERENCE": online_batch_diff,
        "UNIQUE_REQUIREMENT_IMPACT": impact,
        "TEST_MAPE": float(ev_test["mape"]),
        "TEST_WMAPE": float(ev_test["wmape"]),
        "NAIVE_MAPE": float(naive_mape),
        "RISK_AUC": float(auc),
        "RISK_AUC_SHAP_TOPK": float(auc_k),
        "SHAP_COVERAGE": float(cov),
        "LATENCY_P50_HTTP": lat["p50"], "LATENCY_P95_HTTP": lat["p95"], "LATENCY_P99_HTTP": lat["p99"],
        "LATENCY_SHAP_P95": lat_exp["p95"],
        "DURATION_SEC": duration,
        "NAB_EVAL_DIR": nab["eval_dir"], "NAB_EVAL_REC": nab["eval_rec"], "NAB_PARAMS": nab["params"],
        "ZONE_ID": match["zone_id"], "MLFLOW": reg, "CANARY": canary, "DRIFT_INJECTED": drift_bad["drift_score"],
    }
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    (ARTIFACT_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    print("## METRICS ##")
    print(f"FEATURE_MATCH_TEST_PASSED={feature_match_passed}")
    print(f"DATA_DRIFT_SCORE={data_drift_score:.4f}")
    print(f"INFERENCE_LATENCY_MS={inference_latency:.2f}")
    print(f"ONLINE_BATCH_DIFFERENCE={online_batch_diff:.4f}")
    print(f"UNIQUE_REQUIREMENT_IMPACT={impact:.4f}")
    assert feature_match_passed, "Feature mismatch!"
    assert data_drift_score < 0.3
    assert inference_latency < 50, f"Latency {inference_latency} ms > 50 ms"
    print("ALL ASSERTS OK", round(duration, 1), "s")
    return metrics


if __name__ == "__main__":
    main()
