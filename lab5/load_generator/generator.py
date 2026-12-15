#!/usr/bin/env python3
"""Генератор потока поступлений в Kafka (или stdout, если брокера нет)."""
from __future__ import annotations
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import KAFKA_BOOTSTRAP, RISK_COLS, TOPIC_IN
from pipeline.features import build_risk_table, split_time
from pipeline.simulate import build_events


def send_loop(rate: float = 200.0, n: int = 3000):
    events, *_ = build_events(n=n)
    bootstrap = KAFKA_BOOTSTRAP or os.environ.get("KAFKA_BOOTSTRAP", "")
    producer = None
    if bootstrap:
        from kafka import KafkaProducer
        producer = KafkaProducer(
            bootstrap_servers=bootstrap.split(","),
            value_serializer=lambda v: json.dumps(v, default=str).encode("utf-8"),
        )
        print(f"kafka {bootstrap} topic={TOPIC_IN}")
    delay = 1.0 / max(rate, 1.0)
    for ev in events:
        ev["produce_ts"] = time.time()
        payload = {
            "entity_id": ev["entity_id"],
            "event_ts": ev["event_ts"],
            "produce_ts": ev["produce_ts"],
            "is_late": ev.get("is_late", False),
            "features": ev["features"],
        }
        if producer is not None:
            producer.send(TOPIC_IN, payload)
        else:
            print(json.dumps(payload, ensure_ascii=False))
        time.sleep(delay)
    if producer is not None:
        producer.flush()
        print(f"sent {len(events)}")


if __name__ == "__main__":
    rate = float(os.environ.get("RATE", "200"))
    n = int(os.environ.get("N_EVENTS", "3000"))
    send_loop(rate=rate, n=n)
