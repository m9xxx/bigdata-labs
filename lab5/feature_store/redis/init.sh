#!/bin/bash
set -euo pipefail
redis-cli -h "${REDIS_HOST:-redis}" ping
echo "redis готов"
