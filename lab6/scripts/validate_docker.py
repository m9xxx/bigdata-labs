from __future__ import annotations
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_SERVICES = {"job-runner", "prometheus", "grafana", "load-generator"}


def validate() -> dict:
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    services = set(compose.get("services", {}))
    missing = sorted(REQUIRED_SERVICES - services)
    if missing:
        raise AssertionError(f"в compose нет сервисов: {missing}")
    for df in ROOT.rglob("Dockerfile"):
        text = df.read_text(encoding="utf-8")
        if "FROM " not in text:
            raise AssertionError(f"{df} без FROM")
    manifests = list((ROOT / "kubernetes").rglob("*.yaml"))
    if len(manifests) < 5:
        raise AssertionError("мало манифестов kubernetes")
    for p in manifests:
        docs = list(yaml.safe_load_all(p.read_text(encoding="utf-8")))
        if not any(docs):
            raise AssertionError(f"пустой манифест {p}")
    print(f"compose services: {sorted(services)}")
    print(f"k8s manifests: {len(manifests)}")
    return {"services": sorted(services), "manifests": len(manifests)}


if __name__ == "__main__":
    validate()
