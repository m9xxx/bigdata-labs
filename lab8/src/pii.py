"""Presidio + Natasha + кастомные распознаватели СНИЛС/ИНН/паспорта/телефона РФ."""
from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd
from natasha import Doc, MorphVocab, NamesExtractor
from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer, RecognizerRegistry
from presidio_analyzer.nlp_engine import NlpEngineProvider

SNILS_RE = r"\b\d{3}-\d{3}-\d{3}\s\d{2}\b"
INN_RE = r"\b\d{10}(?:\d{2})?\b"
PASSPORT_RE = r"\b\d{2}\s\d{2}\s\d{6}\b"
PHONE_RE = r"(?:\+7|8)[\s\-]?\(?\d{3}\)?[\s\-]?\d{3}[\s\-]?\d{2}[\s\-]?\d{2}"


def _engine() -> AnalyzerEngine:
    provider = NlpEngineProvider(nlp_configuration={
        "nlp_engine_name": "spacy",
        "models": [
            {"lang_code": "ru", "model_name": "ru_core_news_sm"},
            {"lang_code": "en", "model_name": "en_core_web_sm"},
        ],
    })
    nlp = provider.create_engine()
    registry = RecognizerRegistry()
    registry.load_predefined_recognizers(languages=["ru", "en"], nlp_engine=nlp)
    registry.add_recognizer(PatternRecognizer(
        supported_entity="SNILS", supported_language="ru",
        patterns=[Pattern("snils", SNILS_RE, 0.7)],
    ))
    registry.add_recognizer(PatternRecognizer(
        supported_entity="INN", supported_language="ru",
        patterns=[Pattern("inn", INN_RE, 0.4)],
    ))
    registry.add_recognizer(PatternRecognizer(
        supported_entity="PASSPORT_RU", supported_language="ru",
        patterns=[Pattern("passport", PASSPORT_RE, 0.6)],
    ))
    registry.add_recognizer(PatternRecognizer(
        supported_entity="PHONE_RU", supported_language="ru",
        patterns=[Pattern("phone_ru", PHONE_RE, 0.6)],
    ))
    # дубли на en, чтобы язык notes не ломал кастомные правила
    for ent, name, pat, sc in (
        ("SNILS", "snils_en", SNILS_RE, 0.7),
        ("PHONE_RU", "phone_en", PHONE_RE, 0.6),
        ("PASSPORT_RU", "passport_en", PASSPORT_RE, 0.6),
        ("INN", "inn_en", INN_RE, 0.4),
    ):
        registry.add_recognizer(PatternRecognizer(
            supported_entity=ent, supported_language="en",
            patterns=[Pattern(name, pat, sc)],
        ))
    registry.supported_languages = ["ru", "en"]
    return AnalyzerEngine(nlp_engine=nlp, registry=registry, supported_languages=["ru", "en"])


_MORPH = None
_NAMES = None


def _names():
    global _MORPH, _NAMES
    if _NAMES is None:
        _MORPH = MorphVocab()
        _NAMES = NamesExtractor(_MORPH)
    return _NAMES

def natasha_persons(text: str) -> list[dict]:
    found = []
    try:
        for match in _names()(text):
            span = match.span
            val = text[span.start:span.stop]
            if len(val) >= 4:
                found.append({"entity_type": "PERSON", "text": val, "start": span.start, "end": span.stop})
    except Exception:
        # запасной путь: ФИО из трёх заглавных слов
        for m in re.finditer(r"\b[А-ЯЁ][а-яё]+\s+[А-ЯЁ][а-яё]+(?:\s+[А-ЯЁ][а-яё]+)?\b", text):
            found.append({"entity_type": "PERSON", "text": m.group(), "start": m.start(), "end": m.end()})
    return found


@dataclass
class Hit:
    entity_type: str
    text: str
    start: int
    end: int
    source: str


TYPE_MAP = {
    "PERSON": "PERSON", "RU_PASSPORT": "PASSPORT_RU", "PASSPORT_RU": "PASSPORT_RU",
    "PHONE_NUMBER": "PHONE", "PHONE_RU": "PHONE", "LOCATION": "ADDRESS",
    "ADDRESS": "ADDRESS", "SNILS": "SNILS", "INN": "INN", "EMAIL_ADDRESS": "EMAIL",
}


def detect_text(text: str, analyzer: AnalyzerEngine | None = None) -> list[Hit]:
    analyzer = analyzer or _engine()
    hits: list[Hit] = []
    try:
        for r in analyzer.analyze(text=text, language="ru"):
            typ = TYPE_MAP.get(r.entity_type, r.entity_type)
            hits.append(Hit(typ, text[r.start:r.end], r.start, r.end, "presidio"))
    except Exception:
        pass
    # regex fallback (на случай слабого NLP)
    for typ, pat in (("SNILS", SNILS_RE), ("PHONE", PHONE_RE), ("PASSPORT_RU", PASSPORT_RE),
                     ("INN", INN_RE)):
        for m in re.finditer(pat, text):
            hits.append(Hit(typ, m.group(), m.start(), m.end(), "regex"))
    for p in natasha_persons(text):
        hits.append(Hit("PERSON", p["text"], p["start"], p["end"], "natasha"))
    # дедуп по пересечению и типу
    hits = _dedup(hits)
    return hits


def _dedup(hits: list[Hit]) -> list[Hit]:
    out: list[Hit] = []
    for h in sorted(hits, key=lambda x: (x.start, -(x.end - x.start))):
        if any(h.entity_type == o.entity_type and not (h.end <= o.start or h.start >= o.end) for o in out):
            continue
        out.append(h)
    return out


MASK = {
    "PERSON": "[ФИО]", "PHONE": "[ТЕЛЕФОН]", "ADDRESS": "[АДРЕС]", "SNILS": "[СНИЛС]",
    "INN": "[ИНН]", "PASSPORT_RU": "[ПАСПОРТ]", "EMAIL": "[EMAIL]",
}


def mask_text(text: str, hits: list[Hit]) -> str:
    out = text
    for h in sorted(hits, key=lambda x: -x.start):
        token = MASK.get(h.entity_type, f"[{h.entity_type}]")
        out = out[:h.start] + token + out[h.end:]
    return out


def mask_table(df: pd.DataFrame, columns: list[str], analyzer=None) -> tuple[pd.DataFrame, list[dict]]:
    analyzer = analyzer or _engine()
    out = df.copy()
    log = []
    for col in columns:
        new_vals = []
        for i, val in enumerate(out[col].astype(str).fillna("")):
            if not val or val == "nan":
                new_vals.append(val)
                continue
            hits = detect_text(val, analyzer)
            new_vals.append(mask_text(val, hits) if hits else val)
            for h in hits:
                log.append({"row": i, "field": col, "pii_type": h.entity_type, "value": h.text, "source": h.source})
        out[col] = new_vals
    return out, log


def score_detection(planted: pd.DataFrame, found: list[dict]) -> pd.DataFrame:
    """Precision/recall по типам относительно внедрённой разметки."""
    rows = []
    found_by_type: dict[str, list[str]] = {}
    for f in found:
        found_by_type.setdefault(f["pii_type"], []).append(_norm(f["value"]))
    types = sorted(set(planted["pii_type"]) | set(found_by_type))
    # сопоставим PHONE_RU и PHONE и т.п. уже в TYPE_MAP
    for typ in types:
        gold = [_norm(v) for v in planted.loc[planted["pii_type"] == typ, "value"]]
        pred = found_by_type.get(typ, [])
        tp = 0
        used = set()
        for g in gold:
            for j, p in enumerate(pred):
                if j in used:
                    continue
                if g in p or p in g:
                    tp += 1
                    used.add(j)
                    break
        fp = max(0, len(pred) - len(used))
        fn = len(gold) - tp
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        rows.append({"pii_type": typ, "gold": len(gold), "pred": len(pred),
                     "tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec})
    return pd.DataFrame(rows)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).strip().lower())


def leftover_direct_pii(masked: pd.DataFrame, planted: pd.DataFrame, columns: list[str]) -> int:
    blob = " ".join(masked[c].astype(str).str.cat(sep=" ") for c in columns)
    blob_n = _norm(blob)
    n = 0
    for v in planted["value"]:
        if _norm(v) and _norm(v) in blob_n:
            n += 1
    return n
