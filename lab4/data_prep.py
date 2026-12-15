"""Ежедневный спрос на госпитализации и пациентские фичи для модели риска."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from config import DATA_DIR, DEMAND_PATH, FEATURES_PATH, RISK_PATH, TRAIN_END, VAL_END
from hospital_data import load_hospital, SEED

AGE_MID = {
    "[0-10)": 5, "[10-20)": 15, "[20-30)": 25, "[30-40)": 35, "[40-50)": 45,
    "[50-60)": 55, "[60-70)": 65, "[70-80)": 75, "[80-90)": 85, "[90-100)": 95,
}

FEATURE_COLS = [
    "dow", "month", "is_weekend", "is_holiday", "flu_index",
    "lag_1", "lag_7", "lag_14", "lag_28", "roll_mean_7", "roll_mean_28",
]
TARGET = "encounters"
CAT_COLS: list[str] = []

RISK_COLS = [
    "age_mid", "is_female", "time_in_hospital", "num_lab_procedures",
    "num_procedures", "num_medications", "number_outpatient",
    "number_emergency", "number_inpatient", "number_diagnoses",
    "admission_type_id", "insulin_up", "diabetes_med", "med_change",
]


def _calendar_flu(days: pd.DatetimeIndex) -> pd.DataFrame:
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
    return pd.DataFrame({
        "date": days,
        "dow": days.dayofweek,
        "month": days.month,
        "is_weekend": (days.dayofweek >= 5).astype(int),
        "is_holiday": [is_hol(d) for d in days],
        "flu_index": flu,
    })


def build_daily_demand(enc: pd.DataFrame) -> pd.DataFrame:
    enc = enc.copy()
    enc["date"] = pd.to_datetime(enc["admit_ts"]).dt.normalize()
    daily = enc.groupby("date").agg(
        encounters=("encounter_id", "size"),
        early_readmits=("early_readmit", "sum"),
        avg_los=("time_in_hospital", "mean"),
    ).reset_index()
    days = pd.date_range(daily["date"].min(), daily["date"].max(), freq="D")
    daily = daily.set_index("date").reindex(days).fillna(0).rename_axis("date").reset_index()
    cal = _calendar_flu(days)
    daily = daily.merge(cal, on="date", how="left")
    s = daily["encounters"]
    daily["lag_1"] = s.shift(1)
    daily["lag_7"] = s.shift(7)
    daily["lag_14"] = s.shift(14)
    daily["lag_28"] = s.shift(28)
    daily["roll_mean_7"] = s.shift(1).rolling(7, min_periods=3).mean()
    daily["roll_mean_28"] = s.shift(1).rolling(28, min_periods=7).mean()
    daily = daily.dropna(subset=["lag_1", "lag_7", "roll_mean_7"]).reset_index(drop=True)
    return daily


def build_risk_table(enc: pd.DataFrame) -> pd.DataFrame:
    df = enc.loc[enc["is_expired"] == 0].copy()
    df["age_mid"] = df["age"].map(AGE_MID).fillna(65)
    df["is_female"] = (df["gender"] == "Female").astype(int)
    df["insulin_up"] = (df["insulin"] == "Up").astype(int) if "insulin" in df else 0
    df["diabetes_med"] = (df["diabetesMed"] == "Yes").astype(int) if "diabetesMed" in df else 0
    df["med_change"] = (df["change"] == "Ch").astype(int) if "change" in df else 0
    df["entity_id"] = df["encounter_id"].astype("int64")
    df["event_timestamp"] = pd.to_datetime(df["admit_ts"]).astype("datetime64[us]")
    keep = ["entity_id", "event_timestamp", "early_readmit"] + RISK_COLS
    return df[keep].dropna(subset=RISK_COLS).reset_index(drop=True)


def build_feature_table() -> pd.DataFrame:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    shared = Path("/workspace/labs/bigdata/data")
    enc = load_hospital(shared if (shared / "diabetic_data.csv").exists() else DATA_DIR)
    demand = build_daily_demand(enc)
    demand.to_parquet(DEMAND_PATH, index=False)
    demand.to_parquet(FEATURES_PATH, index=False)
    risk = build_risk_table(enc)
    risk.to_parquet(RISK_PATH, index=False)
    return demand


def split_time(df: pd.DataFrame, train_end: str = TRAIN_END, val_end: str = VAL_END):
    ts = pd.to_datetime(df["date"] if "date" in df.columns else df["event_timestamp"])
    return df[ts < train_end], df[(ts >= train_end) & (ts < val_end)], df[ts >= val_end]
