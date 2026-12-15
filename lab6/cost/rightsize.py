#!/usr/bin/env python3
"""Подбор размера инстанса и расчёт экономии (уникальное требование варианта 6)."""
from __future__ import annotations
import json
import os
import resource
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import (
    ARTIFACT_DIR, BASELINE_INSTANCE, BASELINE_REPLICAS, INSTANCE_CATALOG,
    METRICS_PATH, REQUIRED_COST_SAVINGS, SLA_AVAILABILITY, REPORT_DIR,
)
from spark.demand_job import main as run_job, mape


def _rss_mb() -> float:
    # ru_maxrss: Linux в килобайтах
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _cpu_seconds() -> float:
    u = resource.getrusage(resource.RUSAGE_SELF)
    return u.ru_utime + u.ru_stime


def monitor_job():
    """Запускает job, снимает wall/cpu/RSS."""
    rss_peak = [0.0]
    stop = threading.Event()

    def poll():
        while not stop.wait(0.05):
            rss_peak[0] = max(rss_peak[0], _rss_mb())

    th = threading.Thread(target=poll, daemon=True)
    cpu0 = _cpu_seconds()
    rss0 = _rss_mb()
    th.start()
    t0 = time.perf_counter()
    stats = run_job()
    wall = time.perf_counter() - t0
    stop.set()
    th.join(timeout=1)
    cpu = max(_cpu_seconds() - cpu0, 1e-6)
    rss = max(rss_peak[0], _rss_mb(), rss0)
    return stats, wall, cpu, rss


def choose_instance(wall: float, cpu: float, rss_mb: float) -> str:
    # нужные ядра: cpu/wall с запасом 30%, минимум 1; память: 2x RSS + 1 ГБ
    need_vcpu = max(1, int(np.ceil((cpu / wall) * 1.3)))
    need_ram = max(2.0, rss_mb / 1024.0 * 2 + 1.0)
    candidates = []
    for name, spec in INSTANCE_CATALOG.items():
        if spec["vcpu"] >= need_vcpu and spec["ram_gb"] >= need_ram:
            candidates.append((spec["usd_hour"], spec["vcpu"], name))
    if not candidates:
        return "c5.4xlarge"
    candidates.sort()
    return candidates[0][2]


def job_cost(instance: str, replicas: int, duration_sec: float) -> float:
    # поминутная тарификация, минимум 1 минута
    hours = max(duration_sec, 60.0) / 3600.0
    return INSTANCE_CATALOG[instance]["usd_hour"] * replicas * hours


def availability_from_duration(duration_sec: float, window_sec: float = 3600.0, fail_p: float = 0.08) -> float:
    """Вероятность успеть к дедлайну 6:00 при старте за час и одном ретрае.

    fail_p: оценка сбоя попытки (узел, нехватка памяти на oversized/шум).
    Если одна попытка укладывается дважды в окно, доступность = 1 - fail_p^2.
    """
    if duration_sec * 2 > window_sec:
        # успеваем только на одну попытку
        return 1.0 - fail_p
    return 1.0 - fail_p ** 2


def main() -> dict:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stats, wall, cpu, rss = monitor_job()
    chosen = choose_instance(wall, cpu, rss)
    baseline_cost = job_cost(BASELINE_INSTANCE, BASELINE_REPLICAS, wall)
    opt_replicas = 1
    opt_cost = job_cost(chosen, opt_replicas, wall)
    savings = (baseline_cost - opt_cost) / baseline_cost * 100.0
    avail = availability_from_duration(wall)
    # дрифт: сравниваем первую и вторую половину тестового ряда, если есть pred
    drift = 0.0
    try:
        from cost.features import build_daily_demand, TARGET
        d = build_daily_demand()
        mid = len(d) // 2
        a, b = d[TARGET].iloc[:mid].to_numpy(), d[TARGET].iloc[mid:].to_numpy()
        # простой PSI
        bins = np.histogram_bin_edges(a, bins=8)
        ca, _ = np.histogram(a, bins=bins)
        cb, _ = np.histogram(b, bins=bins)
        pa = np.clip(ca / max(ca.sum(), 1), 1e-6, 1)
        pb = np.clip(cb / max(cb.sum(), 1), 1e-6, 1)
        drift = float(np.sum((pa - pb) * np.log(pa / pb)))
    except Exception:
        pass

    # имитация сбоя узла: «упавшая» попытка + ретрай всё ещё внутри окна 05:00-06:00
    retry_ok = (wall * 2) < 3600
    metrics = {
        "REQUIRED_COST_SAVINGS": REQUIRED_COST_SAVINGS,
        "ACHIEVED_COST_SAVINGS": savings,
        "SYSTEM_AVAILABILITY": avail,
        "COST_PER_JOB": opt_cost,
        "BASELINE_COST_PER_JOB": baseline_cost,
        "DATA_DRIFT_SCORE": drift,
        "WALL_SEC": wall,
        "CPU_SEC": cpu,
        "RSS_MB": rss,
        "BASELINE_INSTANCE": BASELINE_INSTANCE,
        "BASELINE_REPLICAS": BASELINE_REPLICAS,
        "OPT_INSTANCE": chosen,
        "OPT_REPLICAS": opt_replicas,
        "RETRY_WITHIN_WINDOW": retry_ok,
        "JOB": stats,
        "SLA_AVAILABILITY": SLA_AVAILABILITY,
    }
    METRICS_PATH.write_text(json.dumps(metrics, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    # график сравнения стоимости
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(["baseline\n2×c5.4xlarge", f"right-size\n1×{chosen}"], [baseline_cost, opt_cost], color=["#c1121f", "#2a6f97"])
        ax.set_ylabel("USD / job (мин. 1 минута)")
        ax.set_title(f"Экономия {savings:.1f}% (нужно ≥ {REQUIRED_COST_SAVINGS:.0f}%)")
        fig.tight_layout()
        fig.savefig(REPORT_DIR / "cost_compare.png", dpi=120)
        plt.close(fig)
    except Exception as exc:
        metrics["plot_error"] = str(exc)
        METRICS_PATH.write_text(json.dumps(metrics, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2, default=str))
    if savings < REQUIRED_COST_SAVINGS:
        raise SystemExit(f"экономия {savings:.2f}% < {REQUIRED_COST_SAVINGS}%")
    if avail < SLA_AVAILABILITY:
        raise SystemExit(f"доступность {avail:.4f} < {SLA_AVAILABILITY}")
    return metrics


if __name__ == "__main__":
    main()
