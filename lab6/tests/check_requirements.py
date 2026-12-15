import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import METRICS_PATH, REQUIRED_COST_SAVINGS, SLA_AVAILABILITY


def _metrics():
    if not METRICS_PATH.exists():
        from cost.rightsize import main
        main()
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def test_cost_optimization():
    m = _metrics()
    savings = (m["BASELINE_COST_PER_JOB"] - m["COST_PER_JOB"]) / m["BASELINE_COST_PER_JOB"] * 100
    assert savings >= REQUIRED_COST_SAVINGS, f"Экономия {savings:.2f}% < {REQUIRED_COST_SAVINGS}%"


def test_sla():
    m = _metrics()
    assert m["SYSTEM_AVAILABILITY"] >= SLA_AVAILABILITY
