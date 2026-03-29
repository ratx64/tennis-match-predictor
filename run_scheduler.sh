#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if [ -f ".env" ]; then
  set -a
  # shellcheck disable=SC1091
  source ".env"
  set +a
fi

if [ -f "venv/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "venv/bin/activate"
elif [ -f ".venv/bin/activate" ]; then
  # shellcheck disable=SC1091
  source ".venv/bin/activate"
fi

mkdir -p logs
STAMP="$(date +%Y%m%d)"
LOG_FILE="logs/scheduler_launcher_${STAMP}.log"

BASE_DELAY=15
MAX_DELAY=300
FAIL_COUNT=0

while true; do
  echo "[$(date '+%F %T')] starting scheduler with args: $*" | tee -a "$LOG_FILE"
  python src/08_scheduler.py "$@" 2>&1 | tee -a "$LOG_FILE"
  CODE=${PIPESTATUS[0]}

  if [ "$CODE" -eq 0 ]; then
    FAIL_COUNT=0
    DELAY=$BASE_DELAY
    echo "[$(date '+%F %T')] scheduler exited cleanly (code=0); restarting in ${DELAY}s" | tee -a "$LOG_FILE"
  else
    FAIL_COUNT=$((FAIL_COUNT + 1))
    EXP=$((FAIL_COUNT - 1))
    if [ "$EXP" -gt 4 ]; then
      EXP=4
    fi
    DELAY=$((BASE_DELAY * (2 ** EXP)))
    if [ "$DELAY" -gt "$MAX_DELAY" ]; then
      DELAY=$MAX_DELAY
    fi
    echo "[$(date '+%F %T')] scheduler exited code=${CODE}; restart #${FAIL_COUNT} in ${DELAY}s" | tee -a "$LOG_FILE"
  fi

  sleep "$DELAY"
done
