"""Оркестрация ELT-пайплайна прогноза спроса на койки (Prefect)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prefect import flow, task, get_run_logger
from pipeline.run import run_pipeline


@task(retries=3, retry_delay_seconds=2, name="extract_validate_load")
def evl_task(batch_id: str, corrupt: bool, schema_drift: bool, simulate_extract_failure: bool) -> dict:
    return run_pipeline(
        batch_id=batch_id,
        simulate_extract_failure=simulate_extract_failure,
        corrupt=corrupt,
        schema_drift=schema_drift,
        run_dbt_models=True,
    )


@task(name="check_admission_type_share")
def type_share_task(admission_type: str) -> dict:
    import duckdb
    from pipeline.config import DUCKDB_PATH

    con = duckdb.connect(str(DUCKDB_PATH), read_only=True)
    try:
        total = con.execute("SELECT SUM(encounters) FROM main.fct_demand_daily").fetchone()[0] or 1
        val = con.execute(
            "SELECT COALESCE(SUM(encounters), 0) FROM main.fct_demand_daily WHERE admission_type = ?",
            [admission_type],
        ).fetchone()[0]
    finally:
        con.close()
    return {"admission_type": admission_type, "encounters": int(val), "share": float(val) / float(total)}


@flow(name="Demand ELT", log_prints=True)
def demand_elt_flow(
    batch_id: str | None = None,
    corrupt: bool = False,
    schema_drift: bool = False,
    simulate_extract_failure: bool = True,
) -> dict:
    logger = get_run_logger()
    metrics = evl_task(batch_id or "prefect", corrupt, schema_drift, simulate_extract_failure)
    types = ["Emergency", "Urgent", "Elective", "Not Available", "NULL"]
    shares = type_share_task.map(types)
    metrics["type_shares"] = [s for s in shares]
    logger.info(
        "ELT готов: delta_rows=%s dlq=%s score=%.2f duration=%.2fs",
        metrics["DELTA_ROWS"],
        metrics["DLQ_ERROR_COUNT"],
        metrics["DATA_QUALITY_SCORE"],
        metrics["PIPELINE_DURATION_SEC"],
    )
    return metrics


if __name__ == "__main__":
    demand_elt_flow()
