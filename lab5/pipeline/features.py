from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from config import DATA_DIR, RISK_COLS, TRAIN_END, VAL_END
from hospital_data import load_hospital

AGE_MID = {
    "[0-10)": 5, "[10-20)": 15, "[20-30)": 25, "[30-40)": 35, "[40-50)": 45,
    "[50-60)": 55, "[60-70)": 65, "[70-80)": 75, "[80-90)": 85, "[90-100)": 95,
}


def load_encounters() -> pd.DataFrame:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    shared = Path("/workspace/labs/bigdata/data")
    return load_hospital(shared if (shared / "diabetic_data.csv").exists() else DATA_DIR)


def build_risk_table(enc: pd.DataFrame | None = None) -> pd.DataFrame:
    df = (enc if enc is not None else load_encounters())
    df = df.loc[df["is_expired"] == 0].copy()
    df["age_mid"] = df["age"].map(AGE_MID).fillna(65)
    df["is_female"] = (df["gender"] == "Female").astype(int)
    df["insulin_up"] = (df["insulin"] == "Up").astype(int) if "insulin" in df else 0
    df["diabetes_med"] = (df["diabetesMed"] == "Yes").astype(int) if "diabetesMed" in df else 0
    df["med_change"] = (df["change"] == "Ch").astype(int) if "change" in df else 0
    df["entity_id"] = df["encounter_id"].astype("int64")
    df["event_timestamp"] = pd.to_datetime(df["admit_ts"])
    keep = ["entity_id", "event_timestamp", "early_readmit"] + RISK_COLS
    return df[keep].dropna(subset=RISK_COLS).reset_index(drop=True)


def split_time(df: pd.DataFrame):
    ts = pd.to_datetime(df["event_timestamp"])
    return df[ts < TRAIN_END], df[(ts >= TRAIN_END) & (ts < VAL_END)], df[ts >= VAL_END]
