from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import great_expectations as ge

from .config import REPORT_DIR
from .errors import DataValidationError, write_dlq, maybe_alert_dlq
from .io_utils import log_event


def _as_dict(res) -> dict:
    if hasattr(res, "to_json_dict"):
        return res.to_json_dict()
    return dict(res)


def run_expectations(df: pd.DataFrame, suite_name: str, batch_id: str, fail_hard: bool = False) -> dict:
    gdf = ge.from_pandas(df)
    checks = []
    if "idempotency_key" in df.columns:
        checks.append(gdf.expect_column_values_to_not_be_null("idempotency_key"))
        checks.append(gdf.expect_column_values_to_be_unique("idempotency_key"))
    if "tpep_pickup_datetime" in df.columns:
        checks.append(gdf.expect_column_values_to_not_be_null("tpep_pickup_datetime"))
    if "PULocationID" in df.columns:
        checks.append(gdf.expect_column_values_to_not_be_null("PULocationID"))
    if "fare_amount" in df.columns:
        checks.append(gdf.expect_column_values_to_be_between("fare_amount", min_value=0, max_value=500))
    if "trip_distance" in df.columns:
        checks.append(gdf.expect_column_values_to_be_between("trip_distance", min_value=0, max_value=200))
    if "hour" in df.columns:
        checks.append(gdf.expect_column_values_to_be_between("hour", min_value=0, max_value=23))
    if "trips" in df.columns:
        checks.append(gdf.expect_column_values_to_be_between("trips", min_value=0, max_value=None))
    if "gender" in df.columns:
        checks.append(gdf.expect_column_values_to_be_in_set("gender", ["Female", "Male"]))
    if "time_in_hospital" in df.columns:
        checks.append(gdf.expect_column_values_to_be_between("time_in_hospital", min_value=1, max_value=14))
    if "admit_ts" in df.columns:
        checks.append(gdf.expect_column_values_to_not_be_null("admit_ts"))
    if "encounter_id" in df.columns:
        checks.append(gdf.expect_column_values_to_be_unique("encounter_id"))
    if "encounters" in df.columns:
        checks.append(gdf.expect_column_values_to_be_between("encounters", min_value=0, max_value=None))

    rows = []
    unexpected_idx = set()
    for res in checks:
        ev = _as_dict(res)
        kwargs = ev.get("expectation_config", {}).get("kwargs", {})
        result = ev.get("result", {})
        col = kwargs.get("column")
        success = bool(ev.get("success"))
        rows.append({
            "suite": suite_name,
            "expectation": ev.get("expectation_config", {}).get("expectation_type"),
            "column": col,
            "success": success,
            "unexpected_percent": result.get("unexpected_percent") or result.get("unexpected_percent_total") or 0,
            "unexpected_count": result.get("unexpected_count") or 0,
        })
        # индексы плохих строк, если GE их отдал
        partial = result.get("partial_unexpected_index_list") or []
        for i in partial:
            if isinstance(i, (int, float)):
                unexpected_idx.add(int(i))

    tbl = pd.DataFrame(rows)
    n_ok = int(tbl["success"].sum()) if len(tbl) else 0
    score = n_ok / len(tbl) if len(tbl) else 1.0

    # Если GE не вернул индексы, собираем явно по правилам
    bad_mask = pd.Series(False, index=df.index)
    if "fare_amount" in df.columns:
        bad_mask |= df["fare_amount"].fillna(-1) < 0
        bad_mask |= df["fare_amount"] > 500
    if "trip_distance" in df.columns:
        bad_mask |= df["trip_distance"].fillna(-1) < 0
        bad_mask |= df["trip_distance"] > 200
    if "idempotency_key" in df.columns:
        bad_mask |= df["idempotency_key"].isna()
    if "PULocationID" in df.columns:
        bad_mask |= df["PULocationID"].isna()
    if "tpep_pickup_datetime" in df.columns:
        pu = pd.to_datetime(df["tpep_pickup_datetime"])
        bad_mask |= (pu < "2024-01-01") | (pu >= "2024-02-01")
    if "tpep_dropoff_datetime" in df.columns and "tpep_pickup_datetime" in df.columns:
        bad_mask |= pd.to_datetime(df["tpep_dropoff_datetime"]) < pd.to_datetime(df["tpep_pickup_datetime"])
    if "gender" in df.columns:
        bad_mask |= ~df["gender"].isin(["Female", "Male"])
    if "time_in_hospital" in df.columns:
        bad_mask |= ~df["time_in_hospital"].between(1, 14)
    if "admit_ts" in df.columns:
        bad_mask |= pd.to_datetime(df["admit_ts"]).isna()
    bad_df = df.loc[bad_mask].copy()
    if len(bad_df):
        write_dlq(bad_df, reason=f"ge_{suite_name}", batch_id=batch_id)
        maybe_alert_dlq(len(bad_df), len(df))

    clean = df.loc[~bad_mask].copy()
    if "idempotency_key" in clean.columns:
        clean = clean.drop_duplicates(subset=["idempotency_key"], keep="first")

    summary = {
        "suite": suite_name,
        "checks": len(tbl),
        "passed": n_ok,
        "score": round(score, 4),
        "input_rows": int(len(df)),
        "clean_rows": int(len(clean)),
        "dlq_rows": int(len(bad_df)),
        "details": rows,
    }
    log_event("ge_validate", suite=suite_name, score=summary["score"], dlq_rows=summary["dlq_rows"])

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / f"ge_{suite_name}_{batch_id}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    write_ge_html(tbl, summary, REPORT_DIR / f"ge_{suite_name}_{batch_id}.html")

    if fail_hard and score < 0.5:
        raise DataValidationError(f"Валидация {suite_name} провалена, score={score:.2f}")
    return {"summary": summary, "clean": clean, "bad": bad_df, "table": tbl}


def write_ge_html(tbl: pd.DataFrame, summary: dict, path: Path) -> None:
    rows_html = "\n".join(
        f"<tr class='{'ok' if r.success else 'bad'}'><td>{r.expectation}</td><td>{r.column}</td>"
        f"<td>{r.success}</td><td>{r.unexpected_percent}</td><td>{r.unexpected_count}</td></tr>"
        for r in tbl.itertuples()
    )
    html = f"""<!DOCTYPE html>
<html lang="ru"><head><meta charset="utf-8"><title>GE {summary['suite']}</title>
<style>
body {{ font-family: sans-serif; margin: 24px; }}
table {{ border-collapse: collapse; width: 100%; }}
th, td {{ border: 1px solid #ccc; padding: 6px 8px; text-align: left; }}
tr.ok td {{ background: #e8f6e8; }}
tr.bad td {{ background: #fdeaea; }}
</style></head><body>
<h1>Great Expectations: {summary['suite']}</h1>
<p>Score: <b>{summary['score']:.2f}</b>. Проверок: {summary['passed']}/{summary['checks']}.
Вход: {summary['input_rows']}, чистых: {summary['clean_rows']}, в DLQ: {summary['dlq_rows']}.</p>
<table>
<thead><tr><th>Проверка</th><th>Поле</th><th>Успех</th><th>Неожиданных, %</th><th>Неожиданных, шт</th></tr></thead>
<tbody>{rows_html}</tbody>
</table>
</body></html>
"""
    path.write_text(html, encoding="utf-8")
