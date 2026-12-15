import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import METRICS_PATH, REQUIRED_LATENCY_MS, MODEL_PATH


def _metrics():
    if not MODEL_PATH.exists():
        from scripts.train_onnx import main as train
        train()
    if not METRICS_PATH.exists():
        from pipeline.simulate import run_pipeline
        run_pipeline()
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def test_latency_requirement():
    """Проверка уникального требования к задержке p99 < 30 мс (вариант 6)."""
    m = _metrics()
    p99 = float(m["MEASURED_P99_LATENCY"])
    assert p99 < REQUIRED_LATENCY_MS, f"p99={p99} мс > {REQUIRED_LATENCY_MS} мс"
