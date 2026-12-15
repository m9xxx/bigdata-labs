# Трек B: cuDF for Apache Spark (GPU)

Этот каталог нужен, только если вы запускаете запрос на своей NVIDIA GPU. На компьютере без GPU сдаётся трек A (он выполнен в основном ноутбуке), плюс этот файл с заготовкой команд. Баллы за отсутствие GPU не снижаются.

Я выполнил трек A локально на CPU (pandas vs Polars vs DuckDB). Трек B ниже нужно прогнать на своей машине: RTX 5060 Ti 16 ГБ, драйвер R525+, Docker с поддержкой GPU.

## Что должно получиться

Тот же `app.py`, что и на CPU. Код приложения не меняется, включается только плагин. Имеет смысл мерить, если запрос на CPU идёт примерно от 30 секунд. На маленьких данных GPU часто не окупается: инициализация executor/GPU занимает 2-3 секунды.

Честные ожидания из официального FAQ (https://nvidia.github.io/cudf-spark/docs/download.html):

| Метрика | Ожидание |
| --- | --- |
| Ускорение | 3-7x, типично около 4x, иногда сильно больше |
| Точка окупаемости | выигрыш примерно от 30 с обработки на запрос |
| GPU на executor | ровно 1 |
| Параллелизм | 2-6 задач на GPU-executor (`spark.task.resource.gpu.amount=0.25` значит 4 задачи) |
| Что ускоряется | GROUP BY, join, sort, окна, запись Parquet/ORC, чтение CSV |
| Что не ускоряется | RDD API, GraphX, построчные Python UDF |

## Подготовка данных

Сначала в ноутбуке (или скриптом) соберите срез, на котором CPU-запрос длится хотя бы 30 секунд. Положите его в `data/encounters_full.parquet`. Если 1 ГБ на CPU считается быстрее 30 секунд, увеличьте срез (параметр `DATA_SCALE="full"` и больше копий).

## Сборка и запуск (Linux или WSL2)

Из корня репозитория лабораторной (рядом с `app.py` и каталогом `gpu/`):

```bash
docker build -t cudf-spark-lab -f gpu/Dockerfile .

docker run --gpus all -it --rm \
  -v "${PWD}":/workspace -w /workspace \
  cudf-spark-lab bash
```

Внутри контейнера сначала CPU, затем GPU:

```bash
# CPU, тот же app.py
/opt/spark/bin/spark-submit \
  --master local[*] \
  app.py --input data/encounters_full.parquet --output data/out_cpu

# GPU: код тот же, меняется только конфигурация
/opt/spark/bin/spark-submit \
  --master local[*] \
  --jars /opt/sparkRapidsPlugin/rapids-4-spark_2.12-26.10.0.jar \
  --conf spark.plugins=com.nvidia.spark.SQLPlugin \
  --conf spark.executor.resource.gpu.amount=1 \
  --conf spark.task.resource.gpu.amount=0.25 \
  --conf spark.executor.resource.gpu.discoveryScript=/opt/sparkRapidsPlugin/getGpusResources.sh \
  --conf spark.rapids.sql.enabled=true \
  app.py --input data/encounters_full.parquet --output data/out_gpu
```

В логе ищите строку `ELAPSED_SEC=...` и сравните два прогона.

Windows: ставьте Docker Desktop с WSL2 backend и NVIDIA Container Toolkit в дистрибутиве WSL. Флаг `--gpus all` с обычного PowerShell может не заработать, надёжнее запускать `docker` из WSL.

## Таблица замеров GPU-трека

GPU-трек в этой работе не выполнялся: выбран разрешённый заданием CPU-фолбэк (Track A: Pandas, Polars, DuckDB), баллы за фолбэк не снижаются.

| Запуск | Время, с | Примечание |
| --- | --- | --- |
| Spark CPU, тот же `app.py` | не выполнялся | желательно >= 30 с |
| Spark + cuDF plugin (GPU) | не выполнялся | |
| Ускорение CPU/GPU | не выполнялся | сравнить с ожиданием 3-7x |
| GPU окупился? | скорее нет на 20-50 МБ | если запрос на CPU короче ~30 с, скорее нет |

Вывод:

> На витрине варианта 6 (20-50 МБ) запрос выполняется меньше секунды, поэтому GPU, скорее всего, не окупится: время уходит на запуск и передачу данных, а не на вычисления. GPU-ускорение имеет смысл на больших объёмах, например на телеметрии (слой C) или при `DATA_SCALE=full`. Для этой витрины достаточно Pandas или DuckDB.

## Трек C (если Docker+GPU не взлетит)

Colab или Kaggle, Runtime -> GPU. Тот же ноутбук и тот же код, что в треках A/B, без переписывания логики. В отчёт добавьте ссылку на ноутбук и пометку, что код запроса не менялся.
