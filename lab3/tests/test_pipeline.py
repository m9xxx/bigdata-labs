from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.run import run_pipeline
from pipeline.load import delta_rowcount, time_travel, current_version
from pipeline.errors import dlq_rowcount


def test_idempotency():
    m1 = run_pipeline(batch_id="idem1", simulate_extract_failure=False, run_dbt_models=True)
    c1 = m1["DELTA_ROWS"]
    m2 = run_pipeline(batch_id="idem2", simulate_extract_failure=False, run_dbt_models=True)
    c2 = m2["DELTA_ROWS"]
    assert c2 == c1, f"Пайплайн не идемпотентен: {c1} -> {c2}"
    assert c2 == m2["IDEMPOTENCY_KEYS"] or c2 >= m2["CLEAN_ROWS"] * 0.99


def test_dlq_fills_on_corrupt():
    before = dlq_rowcount()
    run_pipeline(batch_id="dlq1", simulate_extract_failure=False, corrupt=True, run_dbt_models=False)
    after = dlq_rowcount()
    assert after > before, "DLQ не заполняется"


def test_time_travel_available():
    assert current_version() >= 0
    df0 = time_travel(0)
    assert len(df0) > 0
