#!/usr/bin/env python3
"""Ежедневный прогноз спроса на поступления. Должен успевать к 6:00.

Может работать на pandas (по умолчанию) или на Spark, если SPARK=1.
"""
from __future__ import annotations
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import ARTIFACT_DIR, MAPE_SLA
from cost.features import FEATURE_COLS, TARGET, build_daily_demand, split_time


def mape(y, p):
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), 0, None)
    return float(np.mean(np.abs(y - p) / np.clip(y, 1e-6, None)))


def wmape(y, p):
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), 0, None)
    return float(np.sum(np.abs(y - p)) / max(np.sum(np.abs(y)), 1e-6))


def run_pandas() -> dict:
    t0 = time.perf_counter()
    daily = build_daily_demand()
    tr, va, te = split_time(daily)
    from sklearn.ensemble import GradientBoostingRegressor
    model = GradientBoostingRegressor(
        n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42,
    )
    model.fit(tr[FEATURE_COLS], tr[TARGET])
    pred = np.clip(model.predict(te[FEATURE_COLS]), 0, None)
    te = te.copy()
    te["pred"] = pred
    te["week"] = te["date"].dt.to_period("W")
    weekly = te.groupby("week").agg(y=(TARGET, "sum"), p=("pred", "sum"))
    roll = te.sort_values("date")
    y7 = roll[TARGET].rolling(7).sum()
    p7 = roll["pred"].rolling(7).sum()
    m = ~y7.isna()
    dur = time.perf_counter() - t0
    return {
        "engine": "pandas",
        "duration_sec": dur,
        "n_days": int(len(daily)),
        "test_mape": mape(te[TARGET], pred),
        "test_wmape": wmape(te[TARGET], pred),
        "weekly_mape": mape(weekly.y, weekly.p),
        "rolling7_mape": mape(y7[m], p7[m]),
        "mape_sla": MAPE_SLA,
        "rows": int(len(te)),
    }


def run_spark() -> dict:
    from pyspark.sql import SparkSession
    spark = (
        SparkSession.builder.appName("hospital-demand")
        .config("spark.sql.shuffle.partitions", os.environ.get("SPARK_SHUFFLE", "8"))
        .getOrCreate()
    )
    t0 = time.perf_counter()
    daily = build_daily_demand()
    sdf = spark.createDataFrame(daily)
    n = sdf.count()
    agg = sdf.groupBy("month").count().collect()
    dur = time.perf_counter() - t0
    spark.stop()
    return {"engine": "spark", "duration_sec": dur, "n_days": int(n), "months": len(agg)}


def main():
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    if os.environ.get("SPARK") == "1":
        stats = run_spark()
    else:
        stats = run_pandas()
    (ARTIFACT_DIR / "job_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return stats


if __name__ == "__main__":
    main()
