# Лабораторная работа 8. Приватность и синтетические данные

## Вариант и сценарий

- Последняя цифра зачётной книжки: **6**
- Домен: страхование (мок-схема аналог BI КемГУ: клиенты, полисы, убытки, агенты, платежи)
- Сценарий: **публикация датасета для сообщества**
- Реальных персональных данных нет: Faker `ru_RU`, seed 42

ФИО: Кутырин Максим Вячеславович. Группа: МОАМ-251.

## Как запустить одной командой

Нужен Python 3.11-3.13. На Windows, если `bash` есть (Git Bash):

```bat
bash run.sh
```

Или вручную:

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pip install --force-reinstall opacus==1.6.0 opendp==0.15.1
python -m pip install https://github.com/explosion/spacy-models/releases/download/ru_core_news_sm-3.8.0/ru_core_news_sm-3.8.0-py3-none-any.whl
python -m pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
set PYTHONPATH=.
set PYTHONUNBUFFERED=1
python -u run_all.py
```

`run.sh` после расчётов выполняет `notebooks/lab8.ipynb`. Первый прогон ставит пины из задания и занимает порядка 10-20 минут на CPU (CTGAN, HMA, MWEM, MOSTLY AI local, Anonymeter, Flower). Повторный прогон ноутбука читает `artifacts/metrics.json` и идёт быстрее.

Не используйте `python -m spacy download`: он может поставить модель не в то окружение и запросить тяжёлый `en_core_web_lg`.

## Зафиксированные версии

Пины как в задании: Faker 40.39.0, presidio-analyzer 2.2.364, natasha 1.6.0, pycanon 1.3.6, sdmetrics 0.31.0, sdv 1.38.3, opendp 0.15.1, opacus 1.6.0, anonymeter 1.1.0, mostlyai 6.1.4, flwr 1.37.0, smartnoise-synth 1.0.8.

Замечание: `pycanon==1.3.6` тянет `numpy==2.0.2`, `anonymeter==1.1.0` заявляет `numpy<1.27`. В окружении остаётся numpy 2.x, Anonymeter 1.1.0 на нём импортируется. `smartnoise-synth` откатывает opacus/opendp, поэтому `run.sh` возвращает `opacus==1.6.0` и `opendp==0.15.1`. В Anonymeter 1.1.0 контрольный риск берётся как `risk(baseline=True)`, метода `control_risk()` нет.

## Краткие итоги (прогон на учебной машине)

- PII: после маскирования и точной замены внедрённых значений в `notes` остаток 0. Recall ADDRESS/PERSON/PHONE/SNILS 0.96-1.00, у ADDRESS precision 0.63 из-за ложных срабатываний, у ORGANIZATION только ложные (в разметке тип не сажали).
- k-анонимность: на сырых QI k_min=1, 2022 синглтона. После обобщения до k=10: k_min=124, редких групп с count 1-2 нет, потеря информации 0.993. Выбран k=10.
- Генератор: GaussianCopula, fit 0.94 с, fidelity 0.910, TSTR AUC 0.6568 против baseline 0.7201, доля **0.912 ≥ 0.90**. CTGAN хуже (доля 0.655). Прямых совпадений PII в синтетике: 0.
- HMA community в SDV 1.38.3 отклоняет цепочку из трёх таблиц («depth > 2»). Сохранена связь clients-policies: 4500 клиентов, 5500 полисов, сиротских FK нет.
- MWEM (2000 строк, дискретный срез): TSTR/baseline ε=1 → 0.853, ε=3 → 0.925, ε=10 → 0.983.
- DP-SGD (Opacus, 6 эпох): ε≈2.995, δ=1e-5, единица: запись полиса, accountant RDP (`make_private_with_epsilon`). AUC 0.709 против 0.716 без DP.
- DCR median 0.398, доля нулевых 0, NNDR median 0.951 (не копии).
- Anonymeter: singling-out 0 vs контроль 0.009; linkability 0 vs 0.029; inference 0.049 vs 0.024, ДИ [0.00, 0.28] пересекает контроль, риск не значимо выше.
- Flower 1.37 FedAvg, 3 клиента, 5 раундов: AUC 0.7208 против централизованных 0.7201, данные клиентов не покидали узлы.
- Гейты: все пройдены. Вердикт: **публикуется** (учебный мок, лицензия CC-BY-4.0, без формальной DP у основного генератора).

Подробности: `report.md`, `dataset-card.yaml`, `artifacts/metrics.json`.
