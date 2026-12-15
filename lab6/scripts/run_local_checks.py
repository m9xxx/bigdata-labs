#!/usr/bin/env python3
from __future__ import annotations
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from cost.rightsize import main as rightsize
    from scripts.validate_docker import validate
    print("== right-size + job ==")
    rightsize()
    print("== pytest ==")
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", str(ROOT / "tests")], cwd=str(ROOT))
    if r.returncode != 0:
        raise SystemExit(r.returncode)
    print("== docker/k8s syntax ==")
    validate()
    from tests.metrics import main as print_metrics
    print_metrics()
    print("OK")


if __name__ == "__main__":
    main()
