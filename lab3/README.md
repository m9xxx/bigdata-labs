# Лабораторная работа 3. Промышленные ETL/ELT пайплайны

## Вариант и сценарий

- Последняя цифра зачётной книжки: **6**
- Датасет: Hospital Readmissions (UCI Diabetes 130-US Hospitals)
- Сценарий: **прогнозирование спроса** (ежедневный прогноз повторных госпитализаций и нагрузки на койки готов к 8:00, внешние факторы: сезон гриппа и праздники, при сбое Time Travel)

Метки `admit_ts` синтетические (seed 202406), см. ЛР-1. Группа: МОАМ-251. ФИО: Кутырин Максим Вячеславович.

## Как запустить

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
set PYTHONPATH=.
python -m jupyter notebook lab3_etl_elt.ipynb
```

Или `python -c "from pipeline.run import run_pipeline, print_metrics; print_metrics(run_pipeline())"`. Тесты: `python -m pytest tests/test_pipeline.py -q`. Prefect UI: `docker compose up prefect`. Данные в git не кладём.

## Краткие итоги прогона

- ELT: Delta Lake + DuckDB + dbt. Ключ идемпотентности: `encounter_id`.
- Сырых 101 766, в Delta 101 763 (3 строки с невалидным полом в DLQ). Повторный MERGE: вставок 0, строк столько же. Time Travel v0 = текущей.
- Инъекция 80 порченых `time_in_hospital`: DLQ батча 83, таблица не выросла.
- Schema drift: лишняя колонка ловится, fallback отбрасывает, число строк то же.
- Retries: учебный сбой, успех с третьей попытки.
- dbt: модели и тесты зелёные, витрина `fct_demand_daily` 16 371 строк за 3 653 дня. GE сырого слоя 0,83, витрины 1,00, score 0,92. Прогон 14,04 с.
- Спрос по типу поступления: Emergency 53 988, Elective 18 868, Urgent 18 480.
