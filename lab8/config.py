from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"
VARIANT = 6
DOMAIN = "страхование"
DATASET_NAME = "Мок-схема страховой компании (аналог BI КемГУ)"
BUSINESS_SCENARIO = "Публикация датасета для сообщества"
TARGET = "is_claim"
SEED = 42
N_CLIENTS = 4500
N_AGENTS = 90
N_POLICIES = 5500
N_CLAIMS = 1400
N_PAYMENTS = 7000
# гейты приёмки
TSTR_MIN_RATIO = 0.90
DELTA = 1e-5
