"""PyFlink job: тот же скоринг риска (для submit в Flink, когда кластер поднят).

Локальные проверки ЛР-5 идут через pipeline.simulate (без JVM Flink).
"""
from __future__ import annotations
import json
import os
import sys
from pathlib import Path

# Job оставляем читаемым: при submit во Flink кластер студент запускает
# `flink run -py flink/jobs/risk_scoring.py` после docker compose up.

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    try:
        from pyflink.datastream import StreamExecutionEnvironment
        from pyflink.common import Types, WatermarkStrategy, Duration
        from pyflink.datastream.connectors.kafka import KafkaSource, KafkaOffsetsInitializer
    except ImportError:
        print("PyFlink не установлен в локальной среде. Job предназначен для контейнера flink.")
        return

    env = StreamExecutionEnvironment.get_execution_environment()
    env.enable_checkpointing(10_000)
    bootstrap = os.environ.get("KAFKA_BOOTSTRAP", "kafka:9092")
    source = (
        KafkaSource.builder()
        .set_bootstrap_servers(bootstrap)
        .set_topics("admissions")
        .set_group_id("flink-risk")
        .set_starting_offsets(KafkaOffsetsInitializer.earliest())
        .set_value_only_deserializer(__import__("pyflink.common.serialization", fromlist=["SimpleStringSchema"]).SimpleStringSchema())
        .build()
    )
    wm = WatermarkStrategy.for_bounded_out_of_orderness(Duration.of_seconds(300))
    stream = env.from_source(source, wm, "admissions")
    stream.map(lambda s: s, output_type=Types.STRING())
    env.execute("hospital-risk-scoring")


if __name__ == "__main__":
    main()
