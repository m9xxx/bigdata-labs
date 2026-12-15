import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from monitoring.drift_detection import inject_drift, monitor_numeric


def test_drift_detects_injection():
    rng = np.random.default_rng(0)
    ref = pd.DataFrame({"x": rng.normal(0, 1, 2000), "y": rng.normal(5, 2, 2000)})
    cur = ref.copy()
    ok = monitor_numeric(ref, cur, ["x", "y"])
    assert ok["drift_score"] < 0.3
    bad = monitor_numeric(ref, inject_drift(cur, ["x", "y"], 3.0), ["x", "y"])
    assert bad["drift_score"] > ok["drift_score"]
