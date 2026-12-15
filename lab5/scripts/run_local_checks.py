#!/usr/bin/env python3
"""Локальные проверки без Docker: модель, поток, тесты, метрики, синтаксис compose."""
from __future__ import annotations
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from scripts.train_onnx import main as train
    from pipeline.simulate import run_pipeline
    from scripts.validate_docker import validate
    print("== train ONNX ==")
    train()
    print("== stream pipeline ==")
    metrics = run_pipeline()
    print(metrics)
    print("== pytest ==")
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(ROOT / "tests")],
        cwd=str(ROOT),
    )
    if r.returncode != 0:
        raise SystemExit(r.returncode)
    print("== docker syntax ==")
    validate()
    print("== metrics ==")
    from tests.metrics import main as print_metrics
    print_metrics()
    print("OK")


if __name__ == "__main__":
    main()
