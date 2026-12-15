import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import METRICS_PATH


def main():
    if not METRICS_PATH.exists():
        from cost.rightsize import main as rs
        rs()
    m = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    print("## METRICS ##")
    print(f"REQUIRED_COST_SAVINGS={m['REQUIRED_COST_SAVINGS']}")
    print(f"ACHIEVED_COST_SAVINGS={m['ACHIEVED_COST_SAVINGS']:.2f}")
    print(f"SYSTEM_AVAILABILITY={m['SYSTEM_AVAILABILITY']:.4f}")
    print(f"COST_PER_JOB={m['COST_PER_JOB']:.4f}")
    print(f"DATA_DRIFT_SCORE={m['DATA_DRIFT_SCORE']:.4f}")


if __name__ == "__main__":
    main()
