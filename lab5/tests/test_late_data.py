import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import METRICS_PATH, MODEL_PATH


def _metrics():
    if not MODEL_PATH.exists():
        from scripts.train_onnx import main as train
        train()
    if not METRICS_PATH.exists():
        from pipeline.simulate import run_pipeline
        run_pipeline()
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def test_late_data_handling():
    """Поздние события в пределах allowed lateness учтены, слишком поздние ушли в DLQ."""
    m = _metrics()
    assert m["LATE_COUNTED"] == m["LATE_EXPECTED"], (
        f"late handled {m['LATE_COUNTED']} != {m['LATE_EXPECTED']}"
    )
    assert m["TOO_LATE_DLQ"] == m["TOO_LATE_EXPECTED"]
    assert m["LATE_DATA_HANDLED"] in (1, True)
