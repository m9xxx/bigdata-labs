from __future__ import annotations
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"

VARIANT = int(os.environ.get("LAB_VARIANT", "6"))
DATASET_NAME = "Hospital Readmissions (UCI Diabetes 130-US Hospitals)"
BUSINESS_SCENARIO = "Прогнозирование спроса"
UNIQUE_REQUIREMENT = "Снизить затраты на обработку на 35% через правильные размеры инстансов"
REQUIRED_COST_SAVINGS = 35.0
SLA_AVAILABILITY = 0.99
MAPE_SLA = 0.15
DAILY_DEADLINE = "06:00"
TRAIN_END = "2007-01-01"
VAL_END = "2008-01-01"

# AWS on-demand c5, как в примере задания ($/час). Относительная экономия не зависит от валюты.
# Источник пропорций: c5.4xlarge = $0.768/час за 16 vCPU (текст задания ЛР-6).
INSTANCE_CATALOG = {
    "c5.large":   {"vcpu": 2,  "ram_gb": 4,  "usd_hour": 0.096},
    "c5.xlarge":  {"vcpu": 4,  "ram_gb": 8,  "usd_hour": 0.192},
    "c5.2xlarge": {"vcpu": 8,  "ram_gb": 16, "usd_hour": 0.384},
    "c5.4xlarge": {"vcpu": 16, "ram_gb": 32, "usd_hour": 0.768},
    "r5.4xlarge": {"vcpu": 16, "ram_gb": 128, "usd_hour": 1.152},
}
BASELINE_INSTANCE = "c5.4xlarge"
BASELINE_REPLICAS = 2
