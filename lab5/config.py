from __future__ import annotations
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"
CHECKPOINT_DIR = ARTIFACT_DIR / "checkpoints"
MODEL_PATH = ARTIFACT_DIR / "readmission_risk.onnx"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"

VARIANT = int(os.environ.get("LAB_VARIANT", "6"))
DATASET_NAME = "Hospital Readmissions (UCI Diabetes 130-US Hospitals)"
# Сценарии ЛР-5: fraud / recsys / IoT / тональность. Ближайший аналог для больницы:
# скоринг каждого поступления в потоке, как fraud-scoring транзакции.
BUSINESS_SCENARIO = "Скоринг риска повторной госпитализации в потоке поступлений (аналог Fraud Detection)"
UNIQUE_REQUIREMENT = "p99 < 30 мс"
REQUIRED_LATENCY_MS = 30
ALLOWED_LATENESS_SEC = 300
WINDOW_SEC = 60
TRAIN_END = "2007-01-01"
VAL_END = "2008-01-01"

KAFKA_BOOTSTRAP = os.environ.get("KAFKA_BOOTSTRAP", "")
REDIS_URL = os.environ.get("REDIS_URL", "")
MODEL_URL = os.environ.get("MODEL_URL", "http://127.0.0.1:8000")
TOPIC_IN = os.environ.get("TOPIC_IN", "admissions")
TOPIC_OUT = os.environ.get("TOPIC_OUT", "predictions")
TOPIC_DLQ = os.environ.get("TOPIC_DLQ", "dlq-admissions")

RISK_COLS = [
    "age_mid", "is_female", "time_in_hospital", "num_lab_procedures",
    "num_procedures", "num_medications", "number_outpatient",
    "number_emergency", "number_inpatient", "number_diagnoses",
    "admission_type_id", "insulin_up", "diabetes_med", "med_change",
]
