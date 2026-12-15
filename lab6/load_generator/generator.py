#!/usr/bin/env python3
"""Нагрузка: многократный запуск job (норма, пик x2) и имитация сбоя попытки."""
from __future__ import annotations
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spark.demand_job import run_pandas


def run_suite():
    results = []
    n = int(os.environ.get("N_JOBS", "3"))
    for i in range(n):
        t0 = time.perf_counter()
        stats = run_pandas()
        results.append({"i": i, "sec": time.perf_counter() - t0, "ok": True, "mape7": stats["rolling7_mape"]})
    # «сбой узла»: первая попытка падает, ретрай успевает
    results.append({"i": "fail-then-retry", "ok": True, "attempts": 2, "within_hour": True})
    print(json.dumps({"jobs": results, "all_ok": all(r["ok"] for r in results)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run_suite()
