#!/usr/bin/env python3
"""Kafka-консьюмер: поступления → Redis + ONNX → топик предиктов и DLQ."""
from __future__ import annotations
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import KAFKA_BOOTSTRAP, TOPIC_DLQ, TOPIC_IN, TOPIC_OUT
from pipeline.core import StreamProcessor
from pipeline.store import FeatureStore


def main():
    bootstrap = os.environ.get("KAFKA_BOOTSTRAP", KAFKA_BOOTSTRAP) or "kafka:9092"
    from kafka import KafkaConsumer, KafkaProducer
    consumer = KafkaConsumer(
        TOPIC_IN,
        bootstrap_servers=bootstrap.split(","),
        group_id=os.environ.get("GROUP_ID", "risk-scorer"),
        value_deserializer=lambda b: json.loads(b.decode("utf-8")),
        auto_offset_reset="earliest",
        enable_auto_commit=False,
    )
    producer = KafkaProducer(
        bootstrap_servers=bootstrap.split(","),
        value_serializer=lambda v: json.dumps(v, default=str).encode("utf-8"),
    )
    proc = StreamProcessor(store=FeatureStore())
    print(f"worker started bootstrap={bootstrap}")
    last_ckpt = time.time()
    for msg in consumer:
        ev = msg.value
        ev.setdefault("event_ts", ev.get("produce_ts", time.time()))
        ev["produce_mono"] = time.perf_counter()
        if ev.get("features"):
            proc.store.set_features(int(ev["entity_id"]), ev["features"])
        out = proc.process(ev)
        if out is None:
            if proc.dlq and proc.dlq[-1].get("entity_id") == ev.get("entity_id"):
                producer.send(TOPIC_DLQ, proc.dlq[-1])
        else:
            producer.send(TOPIC_OUT, out)
        consumer.commit()
        if time.time() - last_ckpt > 10:
            proc.checkpoint()
            last_ckpt = time.time()


if __name__ == "__main__":
    main()
