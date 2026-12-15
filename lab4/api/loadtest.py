from __future__ import annotations

import time

import numpy as np
from fastapi.testclient import TestClient

from api.main import app, predict_one


def measure_latency(n: int = 300, zone_id: int = 161, include_http: bool = True) -> dict:
    times = []
    if include_http:
        client = TestClient(app)
        # прогрев
        client.post("/predict", json={"zone_id": zone_id})
        for _ in range(n):
            t0 = time.perf_counter()
            r = client.post("/predict", json={"zone_id": zone_id})
            t1 = time.perf_counter()
            if r.status_code != 200:
                raise RuntimeError(f"predict failed: {r.status_code} {r.text}")
            times.append((t1 - t0) * 1000)
    else:
        predict_one(zone_id)
        for _ in range(n):
            t0 = time.perf_counter()
            predict_one(zone_id)
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000)
    arr = np.array(times)
    return {
        "n": n,
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "mean": float(arr.mean()),
        "max": float(arr.max()),
    }
