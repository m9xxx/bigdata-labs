from __future__ import annotations
import json
from typing import Any
from config import REDIS_URL, RISK_COLS


class FeatureStore:
    """Redis, если задан REDIS_URL, иначе словарь в памяти."""

    def __init__(self):
        self._mem: dict[int, dict[str, float]] = {}
        self._redis = None
        if REDIS_URL:
            import redis
            self._redis = redis.Redis.from_url(REDIS_URL, decode_responses=True)

    def set_features(self, entity_id: int, feats: dict[str, Any]) -> None:
        payload = {c: float(feats[c]) for c in RISK_COLS}
        if self._redis is not None:
            self._redis.hset(f"risk:{int(entity_id)}", mapping={k: str(v) for k, v in payload.items()})
        else:
            self._mem[int(entity_id)] = payload

    def get_features(self, entity_id: int) -> dict[str, float] | None:
        if self._redis is not None:
            raw = self._redis.hgetall(f"risk:{int(entity_id)}")
            if not raw:
                return None
            return {k: float(v) for k, v in raw.items()}
        return self._mem.get(int(entity_id))

    def preload(self, rows) -> None:
        for row in rows:
            self.set_features(int(row["entity_id"]), row)
