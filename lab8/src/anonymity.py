"""k-anonymity через pycanon 1.3.6 и обобщение квазиидентификаторов."""
from __future__ import annotations

import pandas as pd
from pycanon.anonymity import k_anonymity

from data.generate_mock import DISTRICT

QI_RAW = ["birth_year", "region", "gender", "product"]


def age_band_from_year(year: int, width: int = 10) -> str:
    age = 2026 - int(year)
    lo = (age // width) * width
    return f"{lo}-{lo + width - 1}"


def generalize(df: pd.DataFrame, k_level: int) -> pd.DataFrame:
    """k=2: округа; k=5: округа + 10-летние группы; k=10: макрорегион + 20 лет + укрупнённый продукт."""
    out = df.copy()
    years = df["birth_year"].map(lambda y: int(str(y).split("-")[0]) if not (isinstance(y, (int, float)) and y > 1800) else int(y))
    # если уже год рождения
    def as_year(v):
        if isinstance(v, (int, float)) and v > 1800:
            return int(v)
        s = str(v)
        if s.isdigit() and int(s) > 1800:
            return int(s)
        # это уже возрастная группа, восстановить середину нельзя, берём исходный столбец
        return None

    src_year = df["birth_year"].map(as_year)
    if src_year.isna().any():
        src_year = df["birth_year"]

    if k_level >= 2:
        out["region"] = out["region"].map(lambda r: DISTRICT.get(r, r) if r not in {"восток", "запад"} else r)
        out["region"] = out["region"].map(DISTRICT).fillna(out["region"])
    if k_level >= 10:
        east = {"Сибирский", "Уральский"}
        out["region"] = out["region"].map(lambda r: "восток" if r in east or r == "восток" else "запад")
        out["birth_year"] = src_year.map(lambda y: age_band_from_year(int(y), 20) if y is not None and str(y).isdigit() or isinstance(y, (int, float)) else str(y))
        out["product"] = out["product"].map(lambda p: "авто" if p in {"ОСАГО", "КАСКО", "авто"} else "прочее")
    elif k_level >= 5:
        out["birth_year"] = src_year.map(lambda y: age_band_from_year(int(y), 10) if isinstance(y, (int, float)) or str(y).isdigit() else str(y))
    else:
        out["birth_year"] = out["birth_year"].astype(str)
    return out


def qi_stats(df: pd.DataFrame, qi: list[str] = QI_RAW) -> dict:
    g = df.groupby(qi, dropna=False).size()
    k_min = int(k_anonymity(df, qi))
    return {
        "k_min": k_min,
        "n_groups": int(len(g)),
        "n_singletons": int((g == 1).sum()),
        "n_rare_le2": int((g <= 2).sum()),
        "rows_rare_le2": int(g[g <= 2].sum()),
        "max_group": int(g.max()),
    }


def rare_example(df: pd.DataFrame, qi: list[str] = QI_RAW) -> pd.DataFrame:
    g = df.groupby(qi, dropna=False).size().reset_index(name="count")
    rare = g[g["count"] <= 2].sort_values("count")
    if rare.empty:
        return rare
    key = rare.iloc[0]
    mask = pd.Series(True, index=df.index)
    for c in qi:
        mask &= df[c] == key[c]
    return df.loc[mask, qi + [c for c in ("client_id", "policy_id", "full_name") if c in df.columns]]


def information_loss(raw: pd.DataFrame, gen: pd.DataFrame, qi: list[str] = QI_RAW) -> float:
    before = raw.groupby(qi, dropna=False).ngroups
    after = gen.groupby(qi, dropna=False).ngroups
    return float(1.0 - after / max(before, 1))
