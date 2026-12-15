import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import METRICS_PATH, SLA_AVAILABILITY, MAPE_SLA


def _metrics():
    if not METRICS_PATH.exists():
        from cost.rightsize import main
        main()
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def test_sla():
    """SLA сценария прогнозирования спроса: доступность 99%."""
    m = _metrics()
    availability = float(m["SYSTEM_AVAILABILITY"])
    assert availability >= SLA_AVAILABILITY, f"Доступность {availability:.4f} < {SLA_AVAILABILITY}"


def test_job_fits_deadline():
    m = _metrics()
    assert m["WALL_SEC"] < 3600
    assert m["RETRY_WITHIN_WINDOW"] is True


def test_weekly_mape_under_sla():
    m = _metrics()
    assert m["JOB"]["rolling7_mape"] < MAPE_SLA
