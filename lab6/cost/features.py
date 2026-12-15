from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from config import DATA_DIR, TRAIN_END, VAL_END
from hospital_data import load_hospital

FEATURE_COLS = [
    "dow", "month", "is_weekend", "is_holiday", "flu_index",
    "lag_1", "lag_7", "lag_14", "lag_28", "roll_mean_7", "roll_mean_28",
]
TARGET = "encounters"


def load_encounters() -> pd.DataFrame:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    shared = Path("/workspace/labs/bigdata/data")
    return load_hospital(shared if (shared / "diabetic_data.csv").exists() else DATA_DIR)


def build_daily_demand(enc: pd.DataFrame | None = None) -> pd.DataFrame:
    enc = enc if enc is not None else load_encounters()
    enc = enc.copy()
    enc["date"] = pd.to_datetime(enc["admit_ts"]).dt.normalize()
    daily = enc.groupby("date").agg(encounters=("encounter_id", "size")).reset_index()
    days = pd.date_range(daily["date"].min(), daily["date"].max(), freq="D")
    daily = daily.set_index("date").reindex(days).fillna(0).rename_axis("date").reset_index()
    month = days.month
    flu = np.where(np.isin(month, [12, 1, 2]), 1.65,
          np.where(np.isin(month, [3, 11]), 1.25,
          np.where(np.isin(month, [6, 7, 8]), 0.80, 1.00)))
    def is_hol(d):
        if (d.month, d.day) in {(1, 1), (7, 4), (12, 25)}:
            return 1
        if d.month == 11 and d.weekday() == 3 and 22 <= d.day <= 28:
            return 1
        return 0
    daily["dow"] = days.dayofweek
    daily["month"] = days.month
    daily["is_weekend"] = (days.dayofweek >= 5).astype(int)
    daily["is_holiday"] = [is_hol(d) for d in days]
    daily["flu_index"] = flu
    s = daily["encounters"]
    daily["lag_1"] = s.shift(1)
    daily["lag_7"] = s.shift(7)
    daily["lag_14"] = s.shift(14)
    daily["lag_28"] = s.shift(28)
    daily["roll_mean_7"] = s.shift(1).rolling(7, min_periods=3).mean()
    daily["roll_mean_28"] = s.shift(1).rolling(28, min_periods=7).mean()
    return daily.dropna(subset=FEATURE_COLS).reset_index(drop=True)


def split_time(df: pd.DataFrame):
    ts = pd.to_datetime(df["date"])
    return df[ts < TRAIN_END], df[(ts >= TRAIN_END) & (ts < VAL_END)], df[ts >= VAL_END]
