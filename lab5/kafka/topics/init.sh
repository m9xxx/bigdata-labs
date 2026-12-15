#!/bin/bash
set -euo pipefail
BROKER="${KAFKA_BOOTSTRAP:-kafka:9092}"
echo "ожидаю брокер $BROKER"
for i in $(seq 1 30); do
  if kafka-topics.sh --bootstrap-server "$BROKER" --list >/dev/null 2>&1; then
    break
  fi
  sleep 2
done
for t in admissions predictions dlq-admissions; do
  kafka-topics.sh --bootstrap-server "$BROKER" --create --if-not-exists --topic "$t" --partitions 3 --replication-factor 1
done
kafka-topics.sh --bootstrap-server "$BROKER" --list
