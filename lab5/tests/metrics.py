import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import METRICS_PATH, MODEL_PATH


def main():
    if not MODEL_PATH.exists():
        from scripts.train_onnx import main as train
        train()
    if not METRICS_PATH.exists():
        from pipeline.simulate import run_pipeline
        run_pipeline()
    m = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    print("## METRICS ##")
    print(f"REQUIRED_LATENCY={m['REQUIRED_LATENCY']}")
    print(f"MEASURED_P99_LATENCY={m['MEASURED_P99_LATENCY']:.2f}")
    print(f"LATE_DATA_HANDLED={m['LATE_DATA_HANDLED']}")
    print(f"CHECKPOINT_DURATION_SEC={m['CHECKPOINT_DURATION_SEC']:.2f}")
    print(f"DATA_DRIFT_SCORE={m['DATA_DRIFT_SCORE']:.4f}")


if __name__ == "__main__":
    main()
