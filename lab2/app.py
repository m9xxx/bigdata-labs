"""Один и тот же Spark-запрос для CPU и GPU (часть 6). Группировка обращений по специальности и часу."""
from __future__ import annotations

import argparse
from pyspark.sql import SparkSession
from pyspark.sql import functions as F


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="parquet с обращениями")
    p.add_argument("--output", default="/tmp/lab2_agg")
    args = p.parse_args()

    spark = (
        SparkSession.builder.appName("lab2-hospital-agg")
        .config("spark.sql.adaptive.enabled", "true")
        .getOrCreate()
    )
    df = spark.read.parquet(args.input)
    hour_col = F.hour("admit_ts") if "admit_ts" in df.columns else F.lit(0)
    spec = F.coalesce(F.col("medical_specialty"), F.lit("Unknown"))
    early = F.col("early_readmit").cast("int") if "early_readmit" in df.columns else F.lit(0)
    agg = (
        df.withColumn("hour", hour_col)
        .groupBy(spec.alias("medical_specialty"), "hour")
        .agg(
            F.count("*").alias("encounters"),
            F.avg("time_in_hospital").alias("avg_los"),
            F.avg("num_medications").alias("avg_meds"),
            F.sum(early).alias("early_readmits"),
        )
    )
    agg.write.mode("overwrite").parquet(args.output)
    print("rows", agg.count())
    spark.stop()


if __name__ == "__main__":
    main()
