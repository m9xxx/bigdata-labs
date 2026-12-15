from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow as pa
from deltalake import DeltaTable, write_deltalake

from .config import DELTA_TRIPS, DUCKDB_PATH, CALENDAR_PATH, WEATHER_PATH, ZONES_PATH, FLU_PATH
from .io_utils import log_event


def upsert_trips(df: pd.DataFrame, delta_path: Path = DELTA_TRIPS) -> dict:
    """Идемпотентная загрузка: UPSERT по idempotency_key в Delta Lake."""
    delta_path = Path(delta_path)
    delta_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    existed = (delta_path / "_delta_log").exists()
    if not existed:
        write_deltalake(str(delta_path), table, mode="overwrite")
        action = "overwrite"
        merge_stats = {"inserted": len(df), "updated": 0}
    else:
        dt = DeltaTable(str(delta_path))
        metrics = (
            dt.merge(
                table,
                "target.idempotency_key = source.idempotency_key",
                source_alias="source",
                target_alias="target",
            )
            .when_matched_update_all()
            .when_not_matched_insert_all()
            .execute()
        )
        action = "merge"
        merge_stats = dict(metrics) if isinstance(metrics, dict) else {"raw": str(metrics)}
    dt = DeltaTable(str(delta_path))
    version = dt.version()
    hist = list(dt.history(5) or [])
    out = {
        "action": action,
        "version": int(version) if version is not None else 0,
        "rows_in_table": dt.to_pandas().shape[0],
        "metrics": merge_stats,
        "history_len": len(hist),
    }
    log_event("upsert", **{k: v for k, v in out.items() if k != "metrics"}, metrics=str(merge_stats))
    return out


def time_travel(version: int, delta_path: Path = DELTA_TRIPS) -> pd.DataFrame:
    dt = DeltaTable(str(delta_path), version=int(version))
    return dt.to_pandas()


def current_version(delta_path: Path = DELTA_TRIPS) -> int:
    return int(DeltaTable(str(delta_path)).version())


def delta_rowcount(delta_path: Path = DELTA_TRIPS) -> int:
    return DeltaTable(str(delta_path)).to_pandas().shape[0]


def export_to_duckdb() -> None:
    """Сырой слой Delta + измерения кладём в DuckDB, дальше работает dbt (ELT)."""
    import duckdb

    trips = DeltaTable(str(DELTA_TRIPS)).to_pandas()
    flu = pd.read_parquet(FLU_PATH if Path(FLU_PATH).exists() else WEATHER_PATH)
    calendar = pd.read_parquet(CALENDAR_PATH)
    flu["date"] = pd.to_datetime(flu["date"]).dt.date
    calendar["date"] = pd.to_datetime(calendar["date"]).dt.date
    types = pd.read_csv(ZONES_PATH) if Path(ZONES_PATH).exists() else pd.DataFrame({"admission_type_id":[],"description":[]})

    con = duckdb.connect(str(DUCKDB_PATH))
    try:
        con.execute("CREATE SCHEMA IF NOT EXISTS raw")
        con.register("enc_df", trips)
        con.register("flu_df", flu)
        con.register("calendar_df", calendar)
        con.register("types_df", types)
        con.execute("CREATE OR REPLACE TABLE raw.encounters AS SELECT * FROM enc_df")
        con.execute("CREATE OR REPLACE TABLE raw.flu AS SELECT * FROM flu_df")
        con.execute("CREATE OR REPLACE TABLE raw.calendar AS SELECT * FROM calendar_df")
        con.execute("CREATE OR REPLACE TABLE raw.admission_types AS SELECT * FROM types_df")
        counts = {
            "encounters": con.execute("SELECT COUNT(*) FROM raw.encounters").fetchone()[0],
            "flu": con.execute("SELECT COUNT(*) FROM raw.flu").fetchone()[0],
            "calendar": con.execute("SELECT COUNT(*) FROM raw.calendar").fetchone()[0],
            "admission_types": con.execute("SELECT COUNT(*) FROM raw.admission_types").fetchone()[0],
        }
    finally:
        con.close()
    log_event("duckdb_export", **counts)
