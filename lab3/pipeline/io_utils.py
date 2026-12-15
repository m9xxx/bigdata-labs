from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from .config import LOG_DIR


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log_event(event: str, **fields) -> None:
    rec = {"ts": utcnow(), "event": event, **fields}
    line = json.dumps(rec, ensure_ascii=False, default=str)
    print(f"[pipeline] {line}")
    path = LOG_DIR / "pipeline.jsonl"
    with path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def download_file(url: str, dest: Path, expected_size: int | None = None, chunk: int = 512 * 1024) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and expected_size and dest.stat().st_size == expected_size:
        log_event("download_skip", path=str(dest), bytes=dest.stat().st_size)
        return dest
    if dest.exists() and expected_size is None and dest.stat().st_size > 0:
        log_event("download_skip", path=str(dest), bytes=dest.stat().st_size)
        return dest
    headers = {"User-Agent": "Mozilla/5.0 (lab3-bigdata)"}
    if expected_size is None:
        r = requests.get(url, headers=headers, timeout=60)
        r.raise_for_status()
        dest.write_bytes(r.content)
        return dest
    total = expected_size
    tmp = dest.with_suffix(dest.suffix + ".part")
    start = tmp.stat().st_size if tmp.exists() else 0
    with open(tmp, "ab") as f:
        while start < total:
            end = min(start + chunk - 1, total - 1)
            h = dict(headers)
            h["Range"] = f"bytes={start}-{end}"
            ok = False
            for attempt in range(5):
                try:
                    r = requests.get(url, headers=h, timeout=40)
                    r.raise_for_status()
                    if len(r.content) != (end - start + 1):
                        raise IOError("неполный кусок")
                    f.write(r.content)
                    f.flush()
                    ok = True
                    break
                except Exception as exc:
                    time.sleep(1 + attempt)
                    last = exc
            if not ok:
                raise RuntimeError(f"Не удалось скачать {start}-{end}: {last}")
            start = end + 1
    if expected_size and tmp.stat().st_size != expected_size:
        raise RuntimeError("размер не совпал")
    tmp.replace(dest)
    log_event("download_ok", path=str(dest), bytes=dest.stat().st_size)
    return dest


def append_alert(message: str, **fields) -> None:
    rec = {"ts": utcnow(), "level": "alert", "message": message, **fields}
    path = LOG_DIR / "alerts.jsonl"
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    log_event("alert", message=message, **fields)
