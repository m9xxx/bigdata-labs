from __future__ import annotations

import os
from pathlib import Path

VARIANT = int(os.environ.get("LAB_VARIANT", "6"))
DATASET_NAME = "Hospital Readmissions (UCI Diabetes 130-US Hospitals, 1999-2008)"
BUSINESS_SCENARIO = "Прогнозирование спроса"

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
LOG_DIR = ROOT / "logs"
REPORT_DIR = ROOT / "reports"
DELTA_TRIPS = DATA_DIR / "delta" / "raw_encounters"
DLQ_DIR = DATA_DIR / "dlq"
DUCKDB_PATH = DATA_DIR / "warehouse.duckdb"
BASE_ENCOUNTERS = DATA_DIR / "encounters.parquet"
FLU_PATH = DATA_DIR / "flu_daily.parquet"
CALENDAR_PATH = DATA_DIR / "calendar_daily.parquet"
# совместимость со старым именем в load.py
WEATHER_PATH = FLU_PATH
ZONES_PATH = DATA_DIR / "admission_type_map.csv"

DLQ_ALERT_SHARE = 0.02
SLA_SOFT_LIMIT_SEC = 120

EXPECTED_TRIP_COLUMNS = {
    "encounter_id",
    "patient_nbr",
    "race",
    "gender",
    "age",
    "admission_type_id",
    "discharge_disposition_id",
    "admission_source_id",
    "time_in_hospital",
    "medical_specialty",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "diag_1",
    "number_diagnoses",
    "insulin",
    "change",
    "diabetesMed",
    "readmitted",
    "admit_ts",
    "discharge_ts",
    "early_readmit",
    "is_expired",
    "idempotency_key",
}

for p in (DATA_DIR, LOG_DIR, REPORT_DIR, DLQ_DIR, DELTA_TRIPS.parent):
    p.mkdir(parents=True, exist_ok=True)
