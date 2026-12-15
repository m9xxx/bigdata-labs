"""Мок-данные страховой компании, схема-аналог BI КемГУ. Faker ru_RU, seed=42."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from faker import Faker

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import (
    ARTIFACT_DIR, DATA_DIR, N_AGENTS, N_CLAIMS, N_CLIENTS, N_PAYMENTS, N_POLICIES, SEED,
)

REGIONS = [
    "Кемеровская область", "Новосибирская область", "Томская область",
    "Алтайский край", "Красноярский край", "Иркутская область",
    "Москва", "Санкт-Петербург", "Свердловская область", "Республика Татарстан",
    "Ростовская область", "Краснодарский край", "Нижегородская область",
]
PRODUCTS = ["ОСАГО", "КАСКО", "имущество", "жизнь", "ДМС"]
DISTRICT = {
    "Кемеровская область": "Сибирский", "Новосибирская область": "Сибирский",
    "Томская область": "Сибирский", "Алтайский край": "Сибирский",
    "Красноярский край": "Сибирский", "Иркутская область": "Сибирский",
    "Москва": "Центральный", "Санкт-Петербург": "Северо-Западный",
    "Свердловская область": "Уральский", "Республика Татарстан": "Приволжский",
    "Ростовская область": "Южный", "Краснодарский край": "Южный",
    "Нижегородская область": "Приволжский",
}


def snils_from_digits(digits: str) -> str:
    return f"{digits[:3]}-{digits[3:6]}-{digits[6:9]} {digits[9:11]}"


def generate(seed: int = SEED) -> dict[str, pd.DataFrame]:
    Faker.seed(seed)
    fake = Faker("ru_RU")
    rng = np.random.default_rng(seed)

    agents = []
    for i in range(N_AGENTS):
        agents.append({
            "agent_id": i + 1,
            "full_name": fake.name(),
            "branch": rng.choice(REGIONS),
            "experience_years": int(rng.integers(1, 31)),
        })
    agents = pd.DataFrame(agents)

    clients = []
    planted = []  # контролируемые PII для замера precision/recall
    for i in range(N_CLIENTS):
        gender = rng.choice(["Ж", "М"], p=[0.52, 0.48])
        name = fake.name_female() if gender == "Ж" else fake.name_male()
        phone = fake.phone_number()
        email = fake.email()
        address = fake.address().replace("\n", ", ")
        inn = fake.individuals_inn() if hasattr(fake, "individuals_inn") else "".join(str(rng.integers(0, 10)) for _ in range(12))
        passport = f"{rng.integers(10,99):02d} {rng.integers(10,99):02d} {rng.integers(100000,999999)}"
        digits = "".join(str(rng.integers(0, 10)) for _ in range(11))
        snils = snils_from_digits(digits)
        rec = {
            "client_id": i + 1,
            "full_name": name,
            "phone": phone,
            "email": email,
            "address": address,
            "snils": snils,
            "inn": str(inn),
            "passport_no": passport,
            "birth_year": int(rng.integers(1952, 2005)),
            "gender": gender,
            "region": rng.choice(REGIONS),
            "comment": "",
        }
        clients.append(rec)
    clients = pd.DataFrame(clients)

    # целевая вероятность страхового случая зависит от возраста, продукта и региона (для TSTR)
    policies = []
    for j in range(N_POLICIES):
        client = clients.iloc[int(rng.integers(0, len(clients)))]
        product = rng.choice(PRODUCTS, p=[0.34, 0.18, 0.16, 0.14, 0.18])
        start_year = int(rng.integers(2018, 2026))
        premium = int(rng.integers(40, 80) * 100) if product == "ОСАГО" else int(rng.choice([3000, 5000, 8000, 12000, 20000, 35000]))
        coverage = premium * int(rng.choice([20, 40, 80, 120]))
        age = 2026 - int(client.birth_year)
        import math
        logit = -2.4
        if product == "КАСКО":
            logit += 1.6
        elif product == "ДМС":
            logit += 1.0
        elif product == "жизнь":
            logit += 0.7
        elif product == "имущество":
            logit += 0.3
        if age >= 60:
            logit += 1.2
        elif age >= 45:
            logit += 0.5
        if client.region in {"Москва", "Санкт-Петербург"}:
            logit += 0.6
        if client.gender == "М" and product in {"ОСАГО", "КАСКО"}:
            logit += 0.7
        if premium >= 20000:
            logit += 0.5
        p = 1.0 / (1.0 + math.exp(-logit))
        is_claim = int(rng.random() < p)
        policies.append({
            "policy_id": j + 1,
            "client_id": int(client.client_id),
            "agent_id": int(rng.integers(1, N_AGENTS + 1)),
            "product": product,
            "start_year": start_year,
            "premium": premium,
            "coverage_limit": coverage,
            "status": rng.choice(["active", "expired"], p=[0.7, 0.3]),
            "is_claim": is_claim,
        })
    policies = pd.DataFrame(policies)

    claim_policies = policies.loc[policies["is_claim"] == 1, "policy_id"].to_list()
    extra = list(rng.choice(policies["policy_id"].to_numpy(), size=max(0, N_CLAIMS - len(claim_policies)), replace=True))
    claim_ids = (claim_policies + extra)[:N_CLAIMS]
    claims = []
    for k, pid in enumerate(claim_ids, start=1):
        claims.append({
            "claim_id": k,
            "policy_id": int(pid),
            "claim_amount": int(rng.integers(5, 200) * 1000),
            "claim_year": int(rng.integers(2019, 2027)),
            "claim_type": rng.choice(["ДТП", "болезнь", "имущество", "другое"]),
            "notes": rng.choice([
                "стандартное обращение",
                "документы предоставлены полностью",
                "ожидаем акт осмотра",
                "повторное заявление",
            ]),
        })
    claims = pd.DataFrame(claims)

    # внедряем контролируемые PII в notes / comment
    types_plan = (["PERSON"] * 40 + ["PHONE"] * 40 + ["ADDRESS"] * 25 + ["SNILS"] * 25)
    rng.shuffle(types_plan)
    used_clients = clients.sample(n=len(types_plan), random_state=seed).reset_index(drop=True)
    for t, row in zip(types_plan, used_clients.itertuples()):
        idx = int(rng.integers(0, len(claims)))
        if t == "PERSON":
            val = row.full_name
            text = f"контактное лицо: {val}"
        elif t == "PHONE":
            val = row.phone
            text = f"перезвонить по номеру {val}"
        elif t == "ADDRESS":
            val = row.address
            text = f"осмотр по адресу {val}"
        else:
            val = row.snils
            text = f"СНИЛС заявителя {val}"
        claims.at[idx, "notes"] = text
        planted.append({
            "record_type": "claims",
            "record_id": int(claims.at[idx, "claim_id"]),
            "field": "notes",
            "pii_type": t,
            "value": val,
        })
    planted_df = pd.DataFrame(planted)

    payments = []
    for p in range(N_PAYMENTS):
        pid = int(rng.choice(policies["policy_id"].to_numpy()))
        payments.append({
            "payment_id": p + 1,
            "policy_id": pid,
            "amount": int(policies.loc[policies["policy_id"] == pid, "premium"].iloc[0]),
            "pay_year": int(rng.integers(2018, 2027)),
            "method": rng.choice(["карта", "счёт", "наличные"]),
        })
    payments = pd.DataFrame(payments)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    tables = {
        "agents": agents,
        "clients": clients,
        "policies": policies,
        "claims": claims,
        "payments": payments,
        "planted_pii": planted_df,
    }
    for name, df in tables.items():
        df.to_csv(DATA_DIR / f"{name}.csv", index=False)
    return tables


def modeling_table(tables: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    if tables is None:
        tables = {n: pd.read_csv(DATA_DIR / f"{n}.csv") for n in
                  ("agents", "clients", "policies", "claims", "payments")}
    df = tables["policies"].merge(tables["clients"], on="client_id", how="left")
    df["federal_district"] = df["region"].map(DISTRICT)
    df["age"] = 2026 - df["birth_year"]
    return df


if __name__ == "__main__":
    tabs = generate()
    for k, v in tabs.items():
        print(k, v.shape)
    print("claim rate", tabs["policies"]["is_claim"].mean())
    print("planted", tabs["planted_pii"]["pii_type"].value_counts().to_dict())
