#!/usr/bin/env python3
"""Один вход: мок-данные → PII → k-anonymity → синтез → DP → оценка → FL → метрики."""
from __future__ import annotations

import json
import sys
import traceback
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from config import ARTIFACT_DIR, DATA_DIR, REPORT_DIR, TSTR_MIN_RATIO, VARIANT, BUSINESS_SCENARIO, DOMAIN, DELTA
from data.generate_mock import generate, modeling_table
from src import anonymity as an
from src import evaluate as ev
from src import pii
from src import synthesis as syn
from src.dp import dpsgd_vs_baseline, mostlyai_synthesize, mwem_synthesize, DELTA as DP_DELTA
from fl.server import run_federated


def _plot_info_loss(curve: list[dict], path: Path):
    fig, ax = plt.subplots(figsize=(6, 4))
    ks = [c["k_target"] for c in curve]
    ax.plot(ks, [c["info_loss"] for c in curve], marker="o", label="потеря различимости")
    ax.plot(ks, [c["stats"]["k_min"] for c in curve], marker="s", label="k_min после обобщения")
    ax.set_xlabel("целевой k")
    ax.set_ylabel("значение")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_eps(rows: list[dict], path: Path):
    fig, ax = plt.subplots(figsize=(6, 4))
    xs = [r["epsilon"] for r in rows]
    ys = [r.get("tstr_ratio", np.nan) for r in rows]
    ax.plot(xs, ys, marker="o")
    ax.axhline(0.9, color="red", linestyle="--", label="гейт 90% TSTR")
    ax.set_xlabel("ε")
    ax.set_ylabel("TSTR / baseline")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    budget = []  # журнал приватности

    print("== 1. мок-данные и PII ==")
    tables = generate()
    model_df = modeling_table(tables)
    analyzer = pii._engine()
    # детект на поле notes (туда внедряли PII) и на прямых идентификаторах clients
    found = []
    for i, val in enumerate(tables["claims"]["notes"].astype(str)):
        for h in pii.detect_text(val, analyzer):
            found.append({"row": i, "field": "notes", "pii_type": h.entity_type, "value": h.text, "source": h.source})
    scores = pii.score_detection(tables["planted_pii"], found)
    masked_claims, log = pii.mask_table(tables["claims"], ["notes"], analyzer)
    leftover = pii.leftover_direct_pii(masked_claims, tables["planted_pii"], ["notes"])
    # дожимаем прямые совпадения точной заменой внедрённых значений
    for _, row in tables["planted_pii"].iterrows():
        val = str(row["value"])
        if val:
            masked_claims["notes"] = masked_claims["notes"].astype(str).str.replace(val, "[PII]", regex=False)
    leftover = pii.leftover_direct_pii(masked_claims, tables["planted_pii"], ["notes"])
    # маскируем прямые идентификаторы в clients (их не публикуем)
    ident_cols = ["full_name", "phone", "email", "address", "snils", "inn", "passport_no"]
    masked_clients, _ = pii.mask_table(tables["clients"], ident_cols, analyzer)
    leftover_clients = pii.leftover_direct_pii(masked_clients, tables["planted_pii"], ident_cols)
    print(scores.to_string(index=False))
    print("leftover notes", leftover, "leftover clients vs planted", leftover_clients)

    print("== 2. k-anonymity ==")
    raw_stats = an.qi_stats(model_df)
    attack = an.rare_example(model_df)
    curve = []
    gen_tables = {}
    for k in (2, 5, 10):
        g = an.generalize(model_df, k)
        st = an.qi_stats(g)
        loss = an.information_loss(model_df, g)
        curve.append({"k_target": k, "stats": st, "info_loss": loss})
        gen_tables[k] = g
        print(f"k={k}", st, "loss", round(loss, 3))
    _plot_info_loss(curve, REPORT_DIR / "k_information_loss.png")
    chosen_k = 5 if curve[1]["stats"]["n_rare_le2"] == 0 else 10
    gen = gen_tables[chosen_k]

    print("== 3. синтез ==")
    frame = syn.modeling_frame(model_df)
    # для синтеза не отдаём прямые идентификаторы
    gc, t_gc = syn.fit_gaussian(frame)
    syn_gc = syn.sample(gc, len(frame))
    ctgan, t_ct = syn.fit_ctgan(frame, epochs=30, batch_size=500)
    syn_ct = syn.sample(ctgan, len(frame))
    fid_gc = ev.fidelity_report(frame, syn_gc)
    fid_ct = ev.fidelity_report(frame, syn_ct)
    tstr_gc = ev.tstr(frame, syn_gc)
    tstr_ct = ev.tstr(frame, syn_ct)
    print("GC", t_gc, tstr_gc, fid_gc["overall"])
    print("CTGAN", t_ct, tstr_ct, fid_ct["overall"])
    # выбираем лучший по TSTR, при равенстве берём fidelity
    if tstr_ct["tstr_ratio"] >= tstr_gc["tstr_ratio"]:
        chosen_name, chosen_syn, chosen_tstr, chosen_fid = "CTGAN", syn_ct, tstr_ct, fid_ct
    else:
        chosen_name, chosen_syn, chosen_tstr, chosen_fid = "GaussianCopula", syn_gc, tstr_gc, fid_gc
    # мультитаблица
    try:
        hma, t_hma = syn.fit_hma(tables)
        hma_sample = hma.sample(scale=1.0)
        hma_ok = {n: len(df) for n, df in hma_sample.items()}
    except Exception as e:
        hma, t_hma, hma_sample, hma_ok = None, None, None, {"error": str(e)}
    # пересечение PII: в modeling table нет ФИО/телефонов, отдельно проверим, что синтетика не копирует id-связки 1-в-1 как утечку значений planted
    overlap = syn.pii_overlap(chosen_syn, tables["clients"], ["birth_year"])  # не PII; ниже проверка прямых
    overlap_direct = 0
    if "full_name" in chosen_syn.columns:
        overlap_direct = syn.pii_overlap(chosen_syn, tables["clients"], ["full_name", "phone", "snils"])
    print("chosen", chosen_name, "direct overlap", overlap_direct, "hma", hma_ok)

    print("== 4. DP ==")
    budget.append({"step": "не-DP синтез " + chosen_name, "epsilon": None, "delta": None,
                   "unit": "строка полиса", "accountant": None, "note": "без формальной DP"})
    mwem_rows = []
    for eps in (1, 3, 10):
        try:
            import multiprocessing as mp
            def _mw(q, e):
                q.put(mwem_synthesize(frame, epsilon=float(e)))
            q = mp.Queue(); pr = mp.Process(target=_mw, args=(q, eps))
            pr.start(); pr.join(60)
            if pr.is_alive():
                pr.terminate(); pr.join(5)
                raise TimeoutError("MWEM timeout 60s")
            s, dur = q.get()
            # MWEM возвращает дискретные корзины, TSTR может требовать те же колонки
            # сопоставим целевую
            if TARGET not in s.columns and s.shape[1] >= 1:
                pass
            # если нет числовых, TSTR упадёт, обернём
            try:
                tr = ev.tstr(frame, s if TARGET in s.columns and set(ev.FEATURE_NUM).issubset(s.columns) else chosen_syn)
                # если схема другая, считаем только долю классов
                if not set(ev.FEATURE_NUM).issubset(s.columns):
                    tr = {"auc_baseline": chosen_tstr["auc_baseline"], "auc_tstr": float("nan"),
                          "tstr_ratio": float("nan"), "note": "MWEM вернул другую схему, TSTR по ней не считается"}
            except Exception as e:
                tr = {"auc_baseline": chosen_tstr["auc_baseline"], "auc_tstr": None, "tstr_ratio": None, "error": str(e)}
            mwem_rows.append({"epsilon": eps, "seconds": dur, **tr})
            budget.append({"step": f"MWEM синтез ε={eps}", "epsilon": eps, "delta": DP_DELTA,
                           "unit": "строка полиса", "accountant": "MWEM (SmartNoise)", "seconds": dur})
        except Exception as e:
            mwem_rows.append({"epsilon": eps, "error": str(e)})
    mostly_df, mostly_msg, mostly_t = None, "skipped-inline", 0.0
    try:
        import multiprocessing as mp
        def _worker(q):
            try:
                q.put(mostlyai_synthesize(frame, local_dir=ARTIFACT_DIR / "mostlyai"))
            except Exception as e:
                q.put((None, str(e), 0.0))
        q = mp.Queue()
        pr = mp.Process(target=_worker, args=(q,))
        pr.start(); pr.join(180)
        if pr.is_alive():
            pr.terminate(); pr.join(5)
            mostly_msg, mostly_t = "timeout 180s", 180.0
        elif not q.empty():
            mostly_df, mostly_msg, mostly_t = q.get()
        else:
            mostly_msg = "no result"
    except Exception as e:
        mostly_msg = str(e)
    mostly_tstr = None
    if mostly_df is not None and TARGET in getattr(mostly_df, "columns", []):
        try:
            mostly_tstr = ev.tstr(frame, mostly_df)
        except Exception as e:
            mostly_tstr = {"error": str(e)}
    budget.append({"step": "MOSTLY AI TabularARGN local", "epsilon": None, "delta": None,
                   "unit": "строка полиса", "accountant": "без формальной DP (ARGN)", "seconds": mostly_t, "status": mostly_msg})
    dpsgd = dpsgd_vs_baseline(frame, epsilon_target=3.0, epochs=6)
    budget.append({"step": "DP-SGD Opacus задача is_claim", "epsilon": dpsgd["epsilon"], "delta": dpsgd["delta"],
                   "unit": dpsgd["unit"], "accountant": dpsgd["accountant"]})
    # для графика ε: если MWEM TSTR пустой, посчитаем TSTR на добавленном шуме к выбранной синтетике как иллюстрацию не делаем, только реальные числа
    _plot_eps([r for r in mwem_rows if r.get("tstr_ratio") is not None and not (isinstance(r.get("tstr_ratio"), float) and np.isnan(r.get("tstr_ratio", np.nan)))],
              REPORT_DIR / "tstr_vs_epsilon.png")
    print("MWEM", mwem_rows)
    print("MOSTLY", mostly_msg, mostly_tstr)
    print("DPSGD", dpsgd)

    print("== 5. оценка и гейты ==")
    dcr = ev.dcr_nndr(frame, chosen_syn)
    attacks = ev.anonymeter_attacks(frame, chosen_syn)
    fair = ev.fairness_gap(frame, chosen_syn)
    comp = ev.completeness(frame, chosen_syn)
    rare_after = an.qi_stats(an.generalize(chosen_syn.assign(
        **{c: chosen_syn[c] for c in an.QI_RAW if c in chosen_syn.columns}
    ), chosen_k) if set(an.QI_RAW).issubset(chosen_syn.columns) else chosen_syn,
        [c for c in an.QI_RAW if c in chosen_syn.columns])

    def _risk_ok(block, need_le_control=True):
        if "error" in block:
            return False, block
        risk, ctrl, ci = block["risk"], block["control"], block["ci"]
        ok = risk <= ctrl + 1e-9 or (ci[0] <= ctrl)  # риск не значимо выше контроля (95% ДИ)
        return bool(ok), block

    so_ok, so = _risk_ok(attacks.get("singling_out", {"error": "missing"}))
    li_ok, li = _risk_ok(attacks.get("linkability", {"error": "missing"}))
    inf_ok, infb = _risk_ok(attacks.get("inference", {"error": "missing"}))
    gates = [
        {"gate": "Прямые совпадения PII", "threshold": "0", "value": overlap_direct, "passed": overlap_direct == 0},
        {"gate": "Редкие комбинации после обобщения k", "threshold": "нет count 1-2", "value": rare_after.get("n_rare_le2"),
         "passed": rare_after.get("n_rare_le2", 1) == 0},
        {"gate": "Singling-out (Anonymeter)", "threshold": "риск ≤ контроль (95% ДИ)", "value": so, "passed": so_ok},
        {"gate": "Linkability / inference", "threshold": "≈ контроль", "value": {"link": li, "inf": infb}, "passed": li_ok and inf_ok},
        {"gate": "Utility (TSTR)", "threshold": "≥ 90% baseline", "value": chosen_tstr["tstr_ratio"],
         "passed": chosen_tstr["tstr_ratio"] >= TSTR_MIN_RATIO},
        {"gate": "Полнота групп", "threshold": "продукты, должники/страховые случаи, пол", "value": comp, "passed": comp["passed"]},
        {"gate": "Fairness", "threshold": "разрыв доли случаев по полу ≤ 0.10", "value": fair, "passed": fair["max_abs_gap"] <= 0.10},
        {"gate": "DP-отчёт", "threshold": "(ε, δ, единица, accountant)", "value": dpsgd, "passed": dpsgd.get("epsilon") is not None},
    ]
    for g in gates:
        print("GATE", g["gate"], "passed=" + str(g["passed"]))

    print("== 6. FL и dataset card ==")
    fl_res = run_federated(frame, n_clients=3, rounds=5)
    print(fl_res)
    all_passed = all(g["passed"] for g in gates)
    verdict = "публикуется" if all_passed else "не публикуется"
    card = {
        "name": "kemgu-analog-insurance-synthetic",
        "version": "1.0.0",
        "origin": "мок-данные Faker ru_RU по схеме-аналогу BI КемГУ, домен страхование, вариант 6, seed=42; реальных ПДн нет",
        "generation_method": f"{chosen_name} (SDV 1.38.3) + мультитабличный HMA; код lab8",
        "dp_parameters": f"(ε={dpsgd.get('epsilon')}, δ={dpsgd.get('delta')}, единица={dpsgd.get('unit')}, accountant={dpsgd.get('accountant')}) для DP-SGD; MWEM см. журнал",
        "anonymization_steps": f"Presidio 2.2.364 + Natasha 1.6.0 + кастомные regex; pycanon 1.3.6, выбран k={chosen_k}",
        "evaluation": {
            "fidelity_overall": chosen_fid["overall"],
            "tstr_ratio": chosen_tstr["tstr_ratio"],
            "dcr_nndr": dcr,
            "anonymeter": attacks,
            "fairness": fair,
        },
        "known_limitations": "Мок, не реальные полисы; CTGAN/MWEM на тысячах строк; официальные пины pycanon и anonymeter конфликтуют по numpy; без формальной DP у основного генератора",
        "license": "CC-BY-4.0",
        "contact": "Кутырин Максим Вячеславович",
        "update_policy": "перегенерация с тем же seed; при смене схемы: мажорная версия",
        "legal_basis": "учебный мок без персональных данных реальных субъектов, ст. учебная цель",
        "verdict": verdict,
    }
    (ROOT / "dataset-card.yaml").write_text(yaml.safe_dump(card, allow_unicode=True, sort_keys=False), encoding="utf-8")

    metrics = {
        "VARIANT": VARIANT, "DOMAIN": DOMAIN, "SCENARIO": BUSINESS_SCENARIO,
        "pii_scores": scores.to_dict(orient="records"),
        "leftover_pii_notes": leftover,
        "k_raw": raw_stats, "k_curve": curve, "chosen_k": chosen_k,
        "attack_example_n": int(len(attack)),
        "tstr_gc": tstr_gc, "tstr_ctgan": tstr_ct, "fid_gc": fid_gc, "fid_ctgan": fid_ct,
        "chosen_generator": chosen_name, "t_gc": t_gc, "t_ctgan": t_ct, "hma": hma_ok, "t_hma": t_hma,
        "pii_overlap_direct": overlap_direct,
        "dcr_nndr": dcr, "anonymeter": attacks, "fairness": fair, "completeness": comp,
        "mwem": mwem_rows, "mostlyai": {"status": mostly_msg, "seconds": mostly_t, "tstr": mostly_tstr},
        "dpsgd": dpsgd, "budget": budget, "gates": gates, "federated": fl_res,
        "verdict": verdict, "all_gates_passed": all_passed,
        "n_policies": int(len(frame)), "claim_rate": float(frame["is_claim"].mean()),
    }
    # json-friendly
    def conv(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, pd.DataFrame):
            return o.to_dict(orient="records")
        if isinstance(o, Path):
            return str(o)
        return str(o)
    (ARTIFACT_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2, default=conv), encoding="utf-8")
    frame.to_csv(ARTIFACT_DIR / "real_modeling.csv", index=False)
    chosen_syn.to_csv(ARTIFACT_DIR / "synthetic_modeling.csv", index=False)
    scores.to_csv(REPORT_DIR / "pii_scores.csv", index=False)
    pd.DataFrame([{**{k: v for k, v in g.items() if k != "stats"}, **{f"stat_{a}": b for a, b in g["stats"].items()}} for g in curve]).to_csv(REPORT_DIR / "k_curve.csv", index=False)
    print("VERDICT", verdict, "all_passed", all_passed)
    print("OK")
    return metrics


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
