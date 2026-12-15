from __future__ import annotations
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("LAB7_DATA", ROOT / "data"))
SHARED_TAR = Path("/workspace/labs/bigdata/data/cv_ru/train-00003.tar")
ARTIFACT_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"
LANCEDB_DIR = ROOT / "lancedb_data"

VARIANT = 6
DATASET_NAME = "Mozilla Common Voice Russian (scripted speech, лёгкий срез)"
OFFICIAL_DATASET = "mozilla-foundation/common_voice_17_0 (ru)"
BUSINESS_SCENARIO = "Аудиокаталог (классификация и поиск записей)"
UNIQUE_NOTE = "Официальный CV 17.0 с октября 2025 ушёл с Hugging Face на Mozilla Data Collective (~6+ ГБ). По умолчанию берём CC-0 срез Common Voice ru (3774 клипа)."

DEVICE = os.environ.get("DEVICE", "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "auto")
N_SAMPLES = int(os.environ.get("N_SAMPLES", "600"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "8"))
SEED = 42
TARGET = "is_question"
CLAP_MODEL = os.environ.get("CLAP_MODEL", "laion/clap-htsat-unfused")
SAMPLE_RATE = 48000
