import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import METRICS_PATH, REQUIRED_COST_SAVINGS


def _metrics():
    if not METRICS_PATH.exists():
        from cost.rightsize import main
        main()
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def test_cost_optimization():
    """Снижение затрат на обработку ≥ 35% за счёт right-sizing (вариант 6)."""
    m = _metrics()
    savings = float(m["ACHIEVED_COST_SAVINGS"])
    assert savings >= REQUIRED_COST_SAVINGS, f"Экономия {savings:.2f}% < {REQUIRED_COST_SAVINGS}%"
