import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import RISK_PATH


@pytest.mark.skipif(not RISK_PATH.exists(), reason="сначала нужно собрать фичи")
def test_feature_match():
    from feast import FeatureStore
    from config import FEAST_REPO, ARTIFACT_DIR
    from feature_store_app import feature_match_test
    import json

    df = pd.read_parquet(RISK_PATH)
    df["event_timestamp"] = pd.to_datetime(df["event_timestamp"])
    store = FeatureStore(repo_path=str(FEAST_REPO))
    metrics_path = ARTIFACT_DIR / "metrics.json"
    if metrics_path.exists():
        z = int(json.loads(metrics_path.read_text(encoding="utf-8"))["ZONE_ID"])
    else:
        z = int(df["entity_id"].iloc[0])
    res = feature_match_test(store, df, zone_id=z)
    assert res["passed"], f"Feature mismatch maxdiff={res['max_abs_diff']}"
    assert np.allclose(res["fs_features"], res["direct_features"], equal_nan=True, rtol=1e-5, atol=1e-5)
