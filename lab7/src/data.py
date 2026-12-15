"""Загрузка лёгкого среза Common Voice ru (вариант 6)."""
from __future__ import annotations

import json
import os
import re
import shutil
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

from config import DATA_DIR, N_SAMPLES, SEED, SHARED_TAR, TARGET

Q_WORDS = re.compile(r"\b(кто|что|как|где|когда|почему|зачем|ли|разве|неужели|откуда|куда|сколько|какой|какая|какое|какие)\b", re.I)


def _ensure_tar() -> Path:
    dest = DATA_DIR / "train-00003.tar"
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1_000_000:
        return dest
    if SHARED_TAR.exists():
        if dest.exists() or dest == SHARED_TAR:
            return SHARED_TAR if SHARED_TAR.exists() else dest
        shutil.copy2(SHARED_TAR, dest)
        return dest
    url = "https://huggingface.co/datasets/Sh1man/common_voice_21_ru/resolve/main/train/train-00003.tar"
    import urllib.request
    print("скачиваю", url)
    urllib.request.urlretrieve(url, dest)
    return dest


def _table_features(text: str, duration: float) -> dict:
    words = re.findall(r"\w+", text, flags=re.U)
    # не используем знак «?», иначе таблица тривиально решает задачу
    text_nq = text.replace("?", "").replace("？", "")
    return {
        "char_len": len(text_nq),
        "word_count": len(words),
        "avg_word_len": float(np.mean([len(w) for w in words])) if words else 0.0,
        "unique_char_ratio": len(set(text_nq.lower())) / max(len(text_nq), 1),
        "digit_count": sum(ch.isdigit() for ch in text_nq),
        "comma_count": text_nq.count(","),
        "has_q_word": int(bool(Q_WORDS.search(text_nq))),
        "duration": float(duration),
    }


def load_catalog(n_samples: int = N_SAMPLES, seed: int = SEED) -> pd.DataFrame:
    tar_path = _ensure_tar()
    rows = []
    with tarfile.open(tar_path) as tar:
        for m in tar:
            if not m.name.endswith(".json"):
                continue
            data = json.load(tar.extractfile(m))
            text = data["text"]
            dur = float(data.get("duration") or 0)
            rows.append({
                "item_id": data["id"],
                "text": text,
                "duration_raw": dur,
                TARGET: int(("?" in text) or ("？" in text)),
                "mp3_name": data["id"] + ".mp3",
                **_table_features(text, dur),
            })
    df = pd.DataFrame(rows)
    # стратифицированная подвыборка
    rng = np.random.default_rng(seed)
    if n_samples < len(df):
        pos = df[df[TARGET] == 1]
        neg = df[df[TARGET] == 0]
        # не меньше одного класса, не больше доступного и не больше n_samples
        n_pos = min(len(pos), n_samples, max(1, n_samples // 3))
        if n_samples >= 80 and len(pos) >= 80:
            n_pos = min(len(pos), n_samples - 1, max(80, n_samples // 3))
        n_neg = min(len(neg), n_samples - n_pos)
        n_pos = min(len(pos), n_samples - n_neg)
        part = pd.concat([
            pos.sample(n=n_pos, random_state=seed),
            neg.sample(n=n_neg, random_state=seed),
        ], ignore_index=True)
        df = part.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df["item_id_int"] = pd.factorize(df["item_id"])[0].astype("int64")
    return df


def extract_audio(df: pd.DataFrame, out_dir: Path | None = None) -> Path:
    out_dir = out_dir or (DATA_DIR / "clips")
    out_dir.mkdir(parents=True, exist_ok=True)
    need = set(df["mp3_name"])
    missing = [n for n in need if not (out_dir / n).exists()]
    if not missing:
        return out_dir
    tar_path = _ensure_tar()
    want = set(missing)
    with tarfile.open(tar_path) as tar:
        for m in tar:
            name = Path(m.name).name
            if name in want:
                tar.extract(m, path=out_dir)
                # flatten
                src = out_dir / m.name
                if src != out_dir / name and src.exists():
                    src.replace(out_dir / name)
    return out_dir
