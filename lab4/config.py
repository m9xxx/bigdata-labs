from __future__ import annotations
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
REPORT_DIR = ROOT / "reports"
ARTIFACT_DIR = ROOT / "artifacts"
MLRUNS_DIR = ROOT / "mlruns"
FEAST_REPO = ROOT / "feast_repo"

VARIANT = int(os.environ.get("LAB_VARIANT", "6"))
DATA_SCALE = os.environ.get("DATA_SCALE", "full")
DATASET_NAME = "Hospital Readmissions (UCI Diabetes 130-US Hospitals)"
BUSINESS_SCENARIO = "Прогнозирование спроса"
UNIQUE_REQUIREMENT = "Интерпретируемость модели (SHAP)"

MAPE_SLA = 0.15
DAILY_DEADLINE = "06:00"
TRAIN_END = "2007-01-01"
VAL_END = "2008-01-01"
COST_UNDER = 15.0  # недопрогноз койко-дней/случаев, относительные единицы
COST_OVER = 5.0
DRIFT_ALERT = 0.20
DRIFT_HARD = 0.30

NAB_URL = "https://raw.githubusercontent.com/numenta/NAB/master/data/realKnownCause/ambient_temperature_system_failure.csv"
NAB_PATH = DATA_DIR / "ambient_temperature_system_failure.csv"
FEATURES_PATH = DATA_DIR / "demand_features.parquet"
DEMAND_PATH = DATA_DIR / "demand_daily.parquet"
RISK_PATH = DATA_DIR / "risk_features.parquet"
ACCIDENT_1 = ("2013-12-15", "2013-12-30")
ACCIDENT_2 = ("2014-03-29", "2014-04-20")
