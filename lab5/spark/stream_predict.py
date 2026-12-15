#!/usr/bin/env python3
"""Spark Structured Streaming: Kafka (или файлы) → ONNX → предикты.

Запуск в Docker:
  spark-submit --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1 \
    spark/stream_predict.py

Локально без Kafka: SOURCE=file INPUT_DIR=./data/stream_in OUTPUT_DIR=./data/stream_out
"""
from __future__ import annotations
import json
import os
import sys
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, current_timestamp, pandas_udf
from pyspark.sql.types import DoubleType, IntegerType, StringType, StructField, StructType

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import KAFKA_BOOTSTRAP, MODEL_PATH, RISK_COLS, TOPIC_IN, TOPIC_OUT, TOPIC_DLQ

CHECKPOINT = os.environ.get("CHECKPOINT_LOCATION", str(ROOT / "artifacts" / "spark_ckpt"))
SOURCE = os.environ.get("SOURCE", "kafka" if (KAFKA_BOOTSTRAP or os.environ.get("KAFKA_BOOTSTRAP")) else "file")
INPUT_DIR = os.environ.get("INPUT_DIR", str(ROOT / "data" / "stream_in"))
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", str(ROOT / "data" / "stream_out"))
TRIGGER_SEC = int(os.environ.get("TRIGGER_SEC", "2"))
MAX_OFFSETS = os.environ.get("MAX_OFFSETS", "2000")


def make_scorer():
    from pipeline.core import OnnxScorer
    return OnnxScorer(Path(os.environ.get("MODEL_PATH", MODEL_PATH)))


SCHEMA = StructType(
    [StructField("entity_id", IntegerType()), StructField("event_ts", DoubleType()),
     StructField("produce_ts", DoubleType()), StructField("is_late", IntegerType())]
    + [StructField(c, DoubleType()) for c in RISK_COLS]
)


def score_batch(iterator):
    import pandas as pd
    import time
    scorer = make_scorer()
    for pdf in iterator:
        if pdf.empty:
            yield pdf.assign(risk=pd.Series(dtype=float), alert=pd.Series(dtype=int), infer_ms=pd.Series(dtype=float))
            continue
        X = pdf[RISK_COLS].to_numpy()
        t0 = time.perf_counter()
        risk = scorer.predict_proba(X)
        infer = (time.perf_counter() - t0) * 1000 / max(len(pdf), 1)
        out = pdf.copy()
        out["risk"] = risk
        out["alert"] = (out["risk"] >= 0.5).astype(int)
        out["infer_ms"] = infer
        yield out


def main():
    spark = (
        SparkSession.builder.appName("hospital-risk-stream")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.sql.streaming.checkpointLocation", CHECKPOINT)
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    bootstrap = os.environ.get("KAFKA_BOOTSTRAP", KAFKA_BOOTSTRAP)

    if SOURCE == "kafka" and bootstrap:
        raw = (
            spark.readStream.format("kafka")
            .option("kafka.bootstrap.servers", bootstrap)
            .option("subscribe", TOPIC_IN)
            .option("startingOffsets", "earliest")
            .option("maxOffsetsPerTrigger", MAX_OFFSETS)
            .option("failOnDataLoss", "false")
            .load()
        )
        from pyspark.sql.functions import from_json, get_json_object
        json_schema = "entity_id LONG, event_ts DOUBLE, produce_ts DOUBLE, is_late BOOLEAN, features MAP<STRING,DOUBLE>"
        parsed = raw.selectExpr("CAST(value AS STRING) AS value").select(from_json(col("value"), json_schema).alias("e"))
        cols = [col("e.entity_id").alias("entity_id"), col("e.event_ts").alias("event_ts"),
                col("e.produce_ts").alias("produce_ts")]
        for c in RISK_COLS:
            cols.append(col("e.features").getItem(c).alias(c))
        df = parsed.select(*cols)
    else:
        Path(INPUT_DIR).mkdir(parents=True, exist_ok=True)
        df = spark.readStream.schema(SCHEMA).json(INPUT_DIR)

    watermarked = df.withWatermark("event_ts", "5 minutes") if "event_ts" in df.columns else df
    # event_ts как double: водяной знак через timestamp
    from pyspark.sql.functions import to_timestamp, from_unixtime
    if "event_ts" in watermarked.columns:
        watermarked = df.withColumn("event_time", to_timestamp(from_unixtime(col("event_ts").cast("long")))) \
            .withWatermark("event_time", "5 minutes")

    scored = watermarked.mapInPandas(score_batch, schema=StructType(watermarked.schema.fields + [
        StructField("risk", DoubleType()),
        StructField("alert", IntegerType()),
        StructField("infer_ms", DoubleType()),
    ]))

    if SOURCE == "kafka" and bootstrap:
        out = scored.selectExpr("CAST(entity_id AS STRING) AS key",
                                "to_json(struct(*)) AS value")
        q = (
            out.writeStream.format("kafka")
            .option("kafka.bootstrap.servers", bootstrap)
            .option("topic", TOPIC_OUT)
            .option("checkpointLocation", CHECKPOINT)
            .outputMode("append")
            .start()
        )
    else:
        Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
        q = (
            scored.writeStream.format("json")
            .option("path", OUTPUT_DIR)
            .option("checkpointLocation", CHECKPOINT)
            .outputMode("append")
            .trigger(processingTime=f"{TRIGGER_SEC} seconds")
            .start()
        )
    timeout = os.environ.get("STREAM_TIMEOUT_SEC")
    if timeout:
        q.awaitTermination(int(timeout))
        q.stop()
    else:
        q.awaitTermination()


if __name__ == "__main__":
    main()
