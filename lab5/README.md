# Лабораторная работа 5. Потоковая обработка

## Вариант и сценарий

- Последняя цифра зачётной книжки: **6**
- Датасет: Hospital Readmissions (UCI Diabetes 130-US Hospitals)
- Сценарий: **скоринг риска повторной госпитализации в потоке поступлений**. В списке ЛР-5 нет прогноза спроса, ближайший аналог это Fraud Detection (событие пришло, модель сразу ставит оценку риска).
- Уникальное требование: **p99 < 30 мс**
- Требования выбранного сценария, которые тоже проверяются: обработка late data, FPR тревоги < 1%

ФИО: Кутырин Максим Вячеславович. Группа: МОАМ-251. Метки времени синтетические (seed 202406), см. ЛР-1.

## Как запустить

Полный стенд (Kafka KRaft, Spark, Flink UI, Redis, модель, Prometheus, Grafana):

```bat
docker compose up --build
```

UI: Spark http://localhost:8080, Flink http://localhost:8081, Grafana http://localhost:3000 (admin/admin), модель http://localhost:8000/health, Prometheus http://localhost:9090.

Проверки в контейнере:

```bat
docker compose --profile tests up --build tests
```

Spark Structured Streaming (часть 4) отдельно:

```bat
docker compose --profile spark-job up spark-stream
```

Локально, если Docker ещё не поднят (проверка без Docker):

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
set PYTHONPATH=.
python scripts/run_local_checks.py
```

Данные и чекпоинты в git не кладём. CSV датасета должен лежать в `../data/diabetic_data.csv` (общий каталог курса) либо скачается скриптом `hospital_data.py`.

## Краткие итоги

- Модель GradientBoosting → ONNX, test AUC 0,639, порог тревоги FPR 0,86% на тесте (ниже 1%).
- Поток: watermark 5 мин, 80 поздних событий обработаны, 20 слишком поздних ушли в DLQ, чекпоинт и повторный прогон не двоят entity_id.
- Задержка: инференс в пайплайне p99 0,017 мс, HTTP-сервер модели p99 **5,57 мс** < 30 мс.
- Чекпоинт 0,006 с, drift PSI 0,0051.
- Стенд описан в `docker-compose.yml` (Kafka KRaft, Spark, Flink, Redis, сервер модели, Prometheus, Grafana) и запускается командой `docker compose up --build`. Синтаксис compose и Dockerfile проверен, компоненты пайплайна прогнаны локально скриптом `scripts/run_local_checks.py`.
