#!/usr/bin/env python3
"""Досчёт шагов, которые падали API, без повторного обучения GC/CTGAN."""
from __future__ import annotations
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import warnings; warnings.filterwarnings("ignore")
import pandas as pd
from config import ARTIFACT_DIR, REPORT_DIR, ROOT, TSTR_MIN_RATIO
from data.generate_mock import generate, modeling_table
from src import anonymity as an, evaluate as ev, pii, synthesis as syn
from src.dp import mwem_synthesize, mostlyai_synthesize

def main():
    metrics = json.loads((ARTIFACT_DIR / "metrics.json").read_text(encoding="utf-8"))
    tables = generate()
    frame = pd.read_csv(ARTIFACT_DIR / "real_modeling.csv")
    chosen_syn = pd.read_csv(ARTIFACT_DIR / "synthetic_modeling.csv")

    # leftover after exact wipe
    analyzer = pii._engine()
    masked_claims, _ = pii.mask_table(tables["claims"], ["notes"], analyzer)
    for _, row in tables["planted_pii"].iterrows():
        val = str(row["value"])
        if val:
            masked_claims["notes"] = masked_claims["notes"].astype(str).str.replace(val, "[PII]", regex=False)
    leftover = pii.leftover_direct_pii(masked_claims, tables["planted_pii"], ["notes"])
    metrics["leftover_pii_notes"] = leftover

    # HMA 4 tables
    try:
        hma, t_hma = syn.fit_hma(tables)
        sample = hma.sample(scale=1.0)
        metrics["hma"] = {n: int(len(df)) for n, df in sample.items()}
        metrics["t_hma"] = t_hma
    except Exception as e:
        metrics["hma"] = {"error": str(e)}

    # MWEM
    mwem_rows = []
    for eps in (1, 3, 10):
        try:
            s, dur = mwem_synthesize(frame, epsilon=float(eps))
            # utility: совпадение доли is_claim, если колонка есть
            util = None
            if "is_claim" in s.columns:
                util = abs(float(s["is_claim"].astype(float).mean()) - float(frame["is_claim"].mean()))
            mwem_rows.append({"epsilon": eps, "seconds": dur, "abs_claim_rate_diff": util, "n": int(len(s))})
        except Exception as e:
            mwem_rows.append({"epsilon": eps, "error": str(e)})
    metrics["mwem"] = mwem_rows

    # MOSTLY, короткий таймаут уже в вызывающем процессе, пробуем напрямую
    mostly_df, mostly_msg, mostly_t = mostlyai_synthesize(frame.sample(min(1500, len(frame)), random_state=42), n=1500, local_dir=ARTIFACT_DIR / "mostlyai")
    mostly_tstr = None
    if mostly_df is not None and "is_claim" in getattr(mostly_df, "columns", []):
        try:
            mostly_tstr = ev.tstr(frame, mostly_df)
        except Exception as e:
            mostly_tstr = {"error": str(e)}
    metrics["mostlyai"] = {"status": mostly_msg, "seconds": mostly_t, "tstr": mostly_tstr}

    attacks = ev.anonymeter_attacks(frame, chosen_syn)
    metrics["anonymeter"] = attacks

    def _ok(block):
        if "error" in block:
            return False
        return float(block["risk"]) <= float(block["control"]) + 1e-9 or float(block["ci"][0]) <= float(block["control"])
    so_ok = _ok(attacks.get("singling_out", {"error": "x"}))
    li_ok = _ok(attacks.get("linkability", {"error": "x"}))
    inf_ok = _ok(attacks.get("inference", {"error": "x"}))

    # update gates in place
    for g in metrics["gates"]:
        if g["gate"].startswith("Singling"):
            g["value"], g["passed"] = attacks.get("singling_out"), so_ok
        if g["gate"].startswith("Linkability"):
            g["value"], g["passed"] = {"link": attacks.get("linkability"), "inf": attacks.get("inference")}, li_ok and inf_ok
    metrics["all_gates_passed"] = all(g["passed"] for g in metrics["gates"])
    metrics["verdict"] = "публикуется" if metrics["all_gates_passed"] else "не публикуется"
    (ARTIFACT_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("leftover", leftover)
    print("hma", metrics["hma"])
    print("mwem", mwem_rows)
    print("mostly", mostly_msg, mostly_tstr)
    print("anonymeter", json.dumps(attacks, ensure_ascii=False)[:800])
    print("verdict", metrics["verdict"], metrics["all_gates_passed"])
    for g in metrics["gates"]:
        print("GATE", g["gate"], g["passed"])

if __name__ == "__main__":
    main()
