from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from feast import FeatureStore

from config import FEAST_REPO
from data_prep import RISK_COLS

FEAST_OFFLINE = Path(__file__).resolve().parent / "data" / "feast_offline.parquet"
FEAST_FEATURES = [f"risk_features:{c}" for c in RISK_COLS]


def _prepare(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    ts = pd.to_datetime(out["event_timestamp"])
    out["event_timestamp"] = ts.dt.tz_localize("UTC") if ts.dt.tz is None else ts.dt.tz_convert("UTC")
    out["entity_id"] = out["entity_id"].astype("int64")
    cols = ["event_timestamp", "entity_id"] + RISK_COLS
    return out[cols]


def apply_and_materialize(df: pd.DataFrame) -> FeatureStore:
    FEAST_OFFLINE.parent.mkdir(parents=True, exist_ok=True)
    offline = _prepare(df)
    offline.to_parquet(FEAST_OFFLINE, index=False)
    (FEAST_REPO / "data").mkdir(parents=True, exist_ok=True)
    store = FeatureStore(repo_path=str(FEAST_REPO))
    if str(FEAST_REPO) not in sys.path:
        sys.path.insert(0, str(FEAST_REPO))
    import features as feast_features  # noqa
    store.apply([feast_features.patient, feast_features.risk_features])
    start = offline["event_timestamp"].min().to_pydatetime()
    end = (offline["event_timestamp"].max() + pd.Timedelta(hours=1)).to_pydatetime()
    store.materialize(start_date=start, end_date=end)
    return store


def get_features_from_store(entity_id: int, store: FeatureStore) -> np.ndarray:
    res = store.get_online_features(features=FEAST_FEATURES, entity_rows=[{"entity_id": int(entity_id)}]).to_dict()
    vals = []
    for feat in RISK_COLS:
        arr = res.get(feat)
        vals.append(float(arr[0]) if arr is not None and arr[0] is not None else np.nan)
    return np.array(vals, dtype=float)


def calculate_features_directly(entity_id: int, df: pd.DataFrame, ts=None) -> np.ndarray:
    sub = df[df["entity_id"] == int(entity_id)].sort_values("event_timestamp")
    row = sub.iloc[-1]
    return row[RISK_COLS].to_numpy(dtype=float)


def feature_match_test(store: FeatureStore, df: pd.DataFrame, zone_id: int = None) -> dict:
    eid = int(zone_id if zone_id is not None else df["entity_id"].iloc[0])
    fs_vec = get_features_from_store(eid, store)
    direct = calculate_features_directly(eid, df)
    ok = bool(np.allclose(fs_vec, direct, equal_nan=True, rtol=1e-5, atol=1e-5))
    return {"zone_id": eid, "passed": ok, "fs_features": fs_vec, "direct_features": direct,
            "max_abs_diff": float(np.nanmax(np.abs(fs_vec - direct)))}
