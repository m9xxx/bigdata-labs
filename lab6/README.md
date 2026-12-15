# Лабораторная работа 6. DevOps для Big Data

## Вариант и сценарий

- Последняя цифра зачётной книжки: **6**
- Датасет: Hospital Readmissions (UCI Diabetes 130-US Hospitals)
- Сценарий: **прогнозирование спроса** (ежедневный прогноз нагрузки на койки к 6:00, MAPE < 15%, SLA 99% доступности)
- Уникальное требование: **снизить затраты на обработку на 35% через правильные размеры инстансов**

ФИО: Кутырин Максим Вячеславович. Группа: МОАМ-251. Метки времени синтетические (seed 202406), см. ЛР-1.

## Как запустить

Локальные проверки (проверка без Docker):

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
set PYTHONPATH=.
python scripts/run_local_checks.py
```

Наблюдаемость и контейнер job:

```bat
docker compose up --build
docker compose --profile tests up tests
```

Kind-кластер, Spark/Flink operators и манифесты (нужны Docker, kind, kubectl, helm):

```bat
scripts\kind_up.sh
```

CI: workflow GitHub Actions лежит в `.github/workflows/ci.yml`.

## Краткие итоги

- Замер job прогноза: 1,89 с wall, 2,67 с CPU, пик RSS 283 МиБ. Это 1-2 ядра и меньше 1 ГБ RAM, не кластер на 32 ГБ.
- Baseline (типичный «большой» кластер): 2×c5.4xlarge (16 vCPU / 32 ГБ, $0.768/ч, как в тексте задания). Right-size: 1×c5.large (2 vCPU / 4 ГБ, $0.096/ч).
- Экономия **93,75%** ≥ 35%. Cost per job $0,0016 против $0,0256 (поминутная тарификация, минимум 1 минута; job короче минуты).
- Доступность 0,9936 ≥ 0,99: job укладывается в окно 05:00-06:00 даже с одним ретраем при вероятности сбоя попытки 8%.
- Точность: дневной MAPE 17,4% (как в ЛР-4, мелкие счётчики), горизонт 7 дней 5,62%, неделя 5,40% < 15%. Drift PSI 0,0058.
- Инфраструктура описана в `docker-compose.yml` и манифестах `kubernetes/`, kind-кластер поднимается скриптом `scripts/kind_up.sh`. Проверены job, тесты, синтаксис compose, Dockerfile и YAML манифестов.
