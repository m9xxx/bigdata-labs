from __future__ import annotations

import time
import uuid
from pathlib import Path

import pandas as pd

from .config import EXPECTED_TRIP_COLUMNS, REPORT_DIR, SLA_SOFT_LIMIT_SEC, DUCKDB_PATH
from .errors import SchemaDriftError, check_schema, fallback_to_expected_schema, dlq_rowcount
from .extract import add_idempotency_key, build_external_dimensions, extract_trips, load_zones
from .io_utils import append_alert, log_event
from .load import delta_rowcount, export_to_duckdb, time_travel, upsert_trips, current_version
from .validate_ge import run_expectations
from .dbt_runner import run_dbt


def _prepare_batch(raw: pd.DataFrame, corrupt: bool, schema_drift: bool) -> pd.DataFrame:
    df = add_idempotency_key(raw)
    if corrupt:
        n = min(80, len(df))
        df = df.copy()
        col = "time_in_hospital" if "time_in_hospital" in df.columns else "fare_amount"
        df.iloc[:n, df.columns.get_loc(col)] = -999
        log_event("inject_corrupt", rows=n)
    if schema_drift:
        df = df.copy()
        df["unexpected_col"] = "drift"
        log_event("inject_schema_drift", extra="unexpected_col")
        try:
            check_schema(df, EXPECTED_TRIP_COLUMNS)
        except SchemaDriftError:
            df = fallback_to_expected_schema(df, EXPECTED_TRIP_COLUMNS)
            # fallback мог переставить колонки: вернём idempotency_key и исходные поля
    else:
        check_schema(df, EXPECTED_TRIP_COLUMNS)
    return df


def run_pipeline(
    batch_id: str | None = None,
    simulate_extract_failure: bool = True,
    corrupt: bool = False,
    schema_drift: bool = False,
    run_dbt_models: bool = True,
) -> dict:
    batch_id = batch_id or time.strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6]
    t0 = time.perf_counter()
    log_event("pipeline_start", batch_id=batch_id)

    raw = extract_trips(simulate_failure=simulate_extract_failure)
    prepared = _prepare_batch(raw, corrupt=corrupt, schema_drift=schema_drift)
    ge_raw = run_expectations(prepared, "raw_trips", batch_id, fail_hard=False)
    clean = ge_raw["clean"]
    build_external_dimensions(clean)
    upsert_info = upsert_trips(clean)
    export_to_duckdb()

    dbt_info = {}
    if run_dbt_models:
        dbt_info["run"] = run_dbt("run")
        dbt_info["test"] = run_dbt("test")
        # витрина спроса
        import duckdb
        con = duckdb.connect(str(DUCKDB_PATH), read_only=True)
        try:
            mart = con.execute("SELECT * FROM main.fct_demand_daily").df()
        finally:
            con.close()
        ge_mart = run_expectations(mart, "fct_demand_daily", batch_id, fail_hard=False)
        dbt_info["mart_rows"] = int(len(mart))
        dbt_info["mart_score"] = ge_mart["summary"]["score"]

    duration = time.perf_counter() - t0
    if duration > SLA_SOFT_LIMIT_SEC:
        append_alert(
            f"Прогон длился {duration:.1f} с, мягкий лимит {SLA_SOFT_LIMIT_SEC} с",
            duration=duration,
        )

    quality = ge_raw["summary"]["score"]
    if dbt_info.get("mart_score") is not None:
        quality = (quality + dbt_info["mart_score"]) / 2

    metrics = {
        "batch_id": batch_id,
        "IDEMPOTENCY_KEYS": int(clean["idempotency_key"].nunique()),
        "DELTA_ROWS": int(upsert_info["rows_in_table"]),
        "DELTA_VERSION": int(upsert_info["version"]),
        "DLQ_ERROR_COUNT": int(dlq_rowcount()),
        "DATA_QUALITY_SCORE": float(quality),
        "PIPELINE_DURATION_SEC": float(round(duration, 3)),
        "RAW_ROWS": int(len(raw)),
        "CLEAN_ROWS": int(len(clean)),
        "GE_RAW": ge_raw["summary"],
        "UPSERT": upsert_info,
        "DBT": {k: v for k, v in dbt_info.items() if k != "run" and k != "test"},
        "SLA_SOFT_LIMIT_SEC": SLA_SOFT_LIMIT_SEC,
        "SLA_OK": duration <= 4 * 3600,  # жёсткий дедлайн: успеть к 8:00 с запасом
    }
    log_event("pipeline_done", **{k: metrics[k] for k in (
        "batch_id", "DELTA_ROWS", "DLQ_ERROR_COUNT", "DATA_QUALITY_SCORE", "PIPELINE_DURATION_SEC"
    )})
    return metrics


def print_metrics(metrics: dict, idempotency_passed: bool | None = None) -> None:
    print("## METRICS ##")
    if idempotency_passed is not None:
        print(f"IDEMPOTENCY_TEST_PASSED={idempotency_passed}")
    print(f"DLQ_ERROR_COUNT={metrics['DLQ_ERROR_COUNT']}")
    print(f"DATA_QUALITY_SCORE={metrics['DATA_QUALITY_SCORE']:.2f}")
    print(f"PIPELINE_DURATION_SEC={metrics['PIPELINE_DURATION_SEC']:.2f}")
