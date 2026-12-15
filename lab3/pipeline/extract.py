from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tenacity import retry, stop_after_attempt, wait_exponential, RetryCallState

from .config import BASE_ENCOUNTERS, CALENDAR_PATH, FLU_PATH, VARIANT, ZONES_PATH, EXPECTED_TRIP_COLUMNS
from .io_utils import log_event

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from hospital_data import load_hospital, load_mappings, SEED  # noqa: E402

_EXTRACT_ATTEMPTS = {"n": 0}


def _log_retry(state: RetryCallState) -> None:
    log_event(
        "retry",
        attempt=state.attempt_number,
        wait=str(state.next_action),
        error=str(state.outcome.exception()) if state.outcome else None,
    )


def add_idempotency_key(df: pd.DataFrame) -> pd.DataFrame:
    """Ключ: натуральный encounter_id. Он уникален в исходном файле."""
    df = df.copy()
    df["idempotency_key"] = df["encounter_id"].astype("int64").astype(str)
    return df


def build_external_dimensions(trips: pd.DataFrame) -> None:
    """Календарь и индекс сезона гриппа: внешние факторы для прогноза спроса на койки.
    Индекс детерминированный (не API): зима выше, лето ниже, как в модели меток времени.
    """
    ts = pd.to_datetime(trips["admit_ts"])
    start, end = ts.min().normalize(), ts.max().normalize()
    days = pd.date_range(start, end, freq="D")
    month = days.month
    flu = np.where(np.isin(month, [12, 1, 2]), 1.65,
          np.where(np.isin(month, [3, 11]), 1.25,
          np.where(np.isin(month, [6, 7, 8]), 0.80, 1.00)))
    flu_df = pd.DataFrame({"date": days.date, "flu_index": flu, "temp_proxy": 10 - (flu - 1) * 20})
    flu_df.to_parquet(FLU_PATH, index=False)

    def holiday_name(d: pd.Timestamp):
        if d.month == 1 and d.day == 1:
            return "New Year"
        if d.month == 7 and d.day == 4:
            return "Independence Day"
        if d.month == 12 and d.day == 25:
            return "Christmas"
        if d.month == 11 and d.weekday() == 3 and 22 <= d.day <= 28:
            return "Thanksgiving"
        return None

    names = [holiday_name(d) for d in days]
    calendar = pd.DataFrame({
        "date": days.date,
        "dow": days.dayofweek,
        "is_weekend": (days.dayofweek >= 5).astype(int),
        "is_holiday": [int(n is not None) for n in names],
        "holiday_name": names,
    })
    calendar.to_parquet(CALENDAR_PATH, index=False)
    log_event("external_dims", flu_rows=len(flu_df), calendar_rows=len(calendar), seed=SEED)


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=0.2, min=0.2, max=2),
    before_sleep=_log_retry,
    reraise=True,
)
def _maybe_flaky_read(path, simulate_failure: bool) -> pd.DataFrame:
    _EXTRACT_ATTEMPTS["n"] += 1
    if simulate_failure and _EXTRACT_ATTEMPTS["n"] < 3:
        raise ConnectionError(f"учебный сбой извлечения, попытка {_EXTRACT_ATTEMPTS['n']}")
    return pd.read_parquet(path)


def extract_trips(simulate_failure: bool = False) -> pd.DataFrame:
    _EXTRACT_ATTEMPTS["n"] = 0
    if not BASE_ENCOUNTERS.exists():
        shared = Path("/workspace/labs/bigdata/data")
        raw = load_hospital(shared if (shared / "diabetic_data.csv").exists() else ROOT / "data")
        keep = list(EXPECTED_TRIP_COLUMNS - {"idempotency_key"})
        cols = [c for c in keep if c in raw.columns]
        out = raw[cols].copy()
        for c in ("admit_ts", "discharge_ts"):
            if c in out.columns:
                out[c] = pd.to_datetime(out[c]).astype("datetime64[us]")
        out.to_parquet(BASE_ENCOUNTERS, index=False)
        # справочник типов поступления
        maps = load_mappings(shared if (shared / "IDS_mapping.csv").exists() else ROOT / "data")
        m = maps.get("admission_type_id")
        if m is not None:
            m.to_csv(ZONES_PATH, index=False)
    raw = _maybe_flaky_read(BASE_ENCOUNTERS, simulate_failure=simulate_failure)
    log_event("extract_encounters", rows=len(raw), attempts=_EXTRACT_ATTEMPTS["n"], variant=VARIANT)
    return raw


def load_zones() -> pd.DataFrame:
    if ZONES_PATH.exists():
        return pd.read_csv(ZONES_PATH)
    return pd.DataFrame({"admission_type_id": [1], "description": ["Emergency"]})
