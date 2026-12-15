from __future__ import annotations
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_SERVICES = {
    "kafka", "spark-master", "spark-worker", "redis",
    "model-server", "stream-job", "prometheus", "grafana", "load-generator",
}


def validate() -> dict:
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    services = set(compose.get("services", {}))
    missing = sorted(REQUIRED_SERVICES - services)
    if missing:
        raise AssertionError(f"в compose нет сервисов: {missing}")
    dockerfiles = list(ROOT.rglob("Dockerfile"))
    if not dockerfiles:
        raise AssertionError("нет Dockerfile")
    for df in dockerfiles:
        text = df.read_text(encoding="utf-8")
        if "FROM " not in text:
            raise AssertionError(f"{df} без FROM")
        if "FROM scratch" in text and "COPY" not in text:
            raise AssertionError(f"{df} пустой")
    print(f"compose services: {sorted(services)}")
    print(f"Dockerfiles: {len(dockerfiles)}")
    return {"services": sorted(services), "dockerfiles": len(dockerfiles)}


if __name__ == "__main__":
    validate()
