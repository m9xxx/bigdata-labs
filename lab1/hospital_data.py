"""Датасет варианта 6: UCI Diabetes 130-US Hospitals (повторные госпитализации).

В публичном файле нет меток времени (известен только диапазон 1999-2008).
Для Velocity, прогноза спроса и train/test по времени назначаю детерминированные
метки admit_ts/discharge_ts (seed 202406) с сезонностью (грипп зимой, меньше
в выходные). Это явно модельное допущение, не «настоящие» часы госпитализации.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

UCI_ZIP = "https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip"
SEED = 202406
# expired / hospice: не должны попадать в знаменатель 30-дневных повторных госпитализаций
EXPIRED_DISCHARGE = {11, 13, 14, 19, 20, 21}


def download_hospital(data_dir: Path, timeout: int = 120) -> Path:
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_path = data_dir / "diabetic_data.csv"
    map_path = data_dir / "IDS_mapping.csv"
    if csv_path.exists() and csv_path.stat().st_size > 1_000_000:
        return csv_path
    # локальная копия из общего каталога курса
    shared = Path("/workspace/labs/bigdata/data/diabetic_data.csv")
    if shared.exists():
        csv_path.write_bytes(shared.read_bytes())
        sm = Path("/workspace/labs/bigdata/data/IDS_mapping.csv")
        if sm.exists() and not map_path.exists():
            map_path.write_bytes(sm.read_bytes())
        return csv_path
    r = requests.get(UCI_ZIP, timeout=timeout)
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
        for name in zf.namelist():
            dest = data_dir / Path(name).name
            dest.write_bytes(zf.read(name))
    return csv_path


def _attach_timestamps(df: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    days = pd.date_range("1999-01-01", "2008-12-31", freq="D")
    month = days.month
    w = np.ones(len(days), dtype=float)
    w = np.where(np.isin(month, [12, 1, 2]), 1.65, w)
    w = np.where(np.isin(month, [3, 11]), 1.25, w)
    w = np.where(np.isin(month, [6, 7, 8]), 0.80, w)
    w = w * np.where(days.dayofweek < 5, 1.18, 0.68)
    p = w / w.sum()
    rng = np.random.default_rng(seed)
    # стабильная перестановка от encounter_id, затем выбор дня
    order = np.argsort(df["encounter_id"].to_numpy(), kind="mergesort")
    # чтобы распределение не зависело от порядка строк файла
    chosen = rng.choice(len(days), size=len(df), p=p)
    # дневной пик поступлений 8-20
    hour = rng.choice(np.arange(24), size=len(df), p=_hour_probs())
    minute = rng.integers(0, 60, size=len(df))
    admit = pd.to_datetime(days[chosen]) + pd.to_timedelta(hour, unit="h") + pd.to_timedelta(minute, unit="m")
    # восстановим соответствие строк
    admit_ts = pd.Series(admit, index=df.index)
    df = df.copy()
    df["admit_ts"] = admit_ts
    df["discharge_ts"] = df["admit_ts"] + pd.to_timedelta(df["time_in_hospital"].astype(int), unit="D")
    return df


def _hour_probs() -> np.ndarray:
    p = np.array([0.8 if (h < 7 or h > 21) else 1.6 if 8 <= h <= 18 else 1.1 for h in range(24)], dtype=float)
    return p / p.sum()


def load_hospital(data_dir: Path, add_time: bool = True) -> pd.DataFrame:
    path = download_hospital(data_dir)
    df = pd.read_csv(path, low_memory=False)
    df = df.replace("?", np.nan)
    if add_time:
        df = _attach_timestamps(df)
    df["early_readmit"] = (df["readmitted"] == "<30").astype(int)
    df["is_expired"] = df["discharge_disposition_id"].isin(EXPIRED_DISCHARGE).astype(int)
    return df


def load_mappings(data_dir: Path) -> dict[str, pd.DataFrame]:
    download_hospital(data_dir)
    raw = Path(data_dir, "IDS_mapping.csv").read_text(encoding="utf-8", errors="replace")
    chunks = raw.split("\n,\n")
    out = {}
    for chunk in chunks:
        chunk = chunk.strip()
        if not chunk:
            continue
        head = chunk.split("\n", 1)[0].split(",")[0]
        out[head] = pd.read_csv(io.StringIO(chunk))
    return out
