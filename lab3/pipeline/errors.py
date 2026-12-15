from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import DLQ_ALERT_SHARE, DLQ_DIR, EXPECTED_TRIP_COLUMNS
from .io_utils import append_alert, log_event, utcnow


class DataValidationError(Exception):
    pass


class SchemaDriftError(Exception):
    pass


def write_dlq(df: pd.DataFrame, reason: str, batch_id: str) -> Path:
    DLQ_DIR.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    out["dlq_reason"] = reason
    out["dlq_ts"] = utcnow()
    out["batch_id"] = batch_id
    path = DLQ_DIR / f"dlq_{batch_id}_{reason}.parquet"
    # если файл уже есть (повторный прогон), дописываем
    if path.exists():
        prev = pd.read_parquet(path)
        out = pd.concat([prev, out], ignore_index=True)
    out.to_parquet(path, index=False)
    log_event("dlq_write", path=str(path), rows=len(df), reason=reason)
    return path


def dlq_rowcount() -> int:
    if not DLQ_DIR.exists():
        return 0
    total = 0
    for p in DLQ_DIR.glob("*.parquet"):
        try:
            total += len(pd.read_parquet(p, columns=["dlq_reason"]))
        except Exception:
            continue
    return total


def maybe_alert_dlq(bad_rows: int, total_rows: int) -> None:
    share = bad_rows / total_rows if total_rows else 0.0
    if share >= DLQ_ALERT_SHARE or bad_rows >= 100:
        append_alert(
            f"В DLQ ушло {bad_rows} записей ({share:.1%} от батча)",
            bad_rows=bad_rows,
            share=share,
        )


def check_schema(df: pd.DataFrame, expected: set[str] | None = None) -> None:
    expected = expected or EXPECTED_TRIP_COLUMNS
    cols = set(df.columns)
    missing = sorted(expected - cols)
    extra = sorted(cols - expected)
    if missing or extra:
        log_event("schema_drift", missing=missing, extra=extra)
        append_alert(
            "Обнаружен schema drift",
            missing=missing,
            extra=extra,
        )
        raise SchemaDriftError(
            f"Схема изменилась: нет {missing}, лишние {extra}"
        )


def fallback_to_expected_schema(df: pd.DataFrame, expected: set[str] | None = None) -> pd.DataFrame:
    """Мягкий fallback: лишние колонки отбрасываем, недостающие добавляем как NULL,
    загрузка не падает, но схема целевой таблицы не разъезжается.
    """
    expected = expected or EXPECTED_TRIP_COLUMNS
    out = df.copy()
    extra = [c for c in out.columns if c not in expected]
    if extra:
        out = out.drop(columns=extra)
    for col in expected:
        if col not in out.columns:
            out[col] = pd.NA
    log_event("schema_fallback", dropped=extra)
    return out[sorted(expected)] if False else out  # сохраняем исходный порядок ожидаемых
