#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${ROOT_DIR}/venv/bin/python"
BASH_BIN="/bin/bash"
HEALTH_CRON="*/5 * * * *"
BACKUP_CRON="30 2 * * *"
MAX_AGE_SECONDS="900"
DISK_PATH="${ROOT_DIR}"
MIN_FREE_GB="2"
MIN_FREE_PCT="10"
SKIP_PID_CHECK=0
LOG_DIR="${ROOT_DIR}/logs"

usage() {
  cat <<EOF
Usage: $(basename "$0") [options]

Options:
  --root-dir PATH           Project root (default: auto-detected)
  --python-bin PATH         Python executable for healthcheck (default: <root>/venv/bin/python)
  --bash-bin PATH           Bash executable for backup script (default: /bin/bash)
  --health-cron EXPR        Cron expression for healthcheck (default: "*/5 * * * *")
  --backup-cron EXPR        Cron expression for backup (default: "30 2 * * *")
  --max-age-seconds N       Heartbeat max age for healthcheck (default: 900)
  --disk-path PATH          Path to monitor disk space on (default: <root>)
  --min-free-gb N           Minimum free GB required (default: 2)
  --min-free-pct N          Minimum free percent required (default: 10)
  --skip-pid-check          Skip heartbeat PID liveness check
  --log-dir PATH            Log output directory (default: <root>/logs)
  --dry-run                 Print resulting cron entries without installing
  -h, --help                Show this help

Examples:
  bash scripts/install_ops_cron.sh
  bash scripts/install_ops_cron.sh --health-cron "*/2 * * * *" --backup-cron "0 3 * * *"
EOF
}

DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --root-dir)
      ROOT_DIR="$2"
      shift 2
      ;;
    --python-bin)
      PYTHON_BIN="$2"
      shift 2
      ;;
    --bash-bin)
      BASH_BIN="$2"
      shift 2
      ;;
    --health-cron)
      HEALTH_CRON="$2"
      shift 2
      ;;
    --backup-cron)
      BACKUP_CRON="$2"
      shift 2
      ;;
    --max-age-seconds)
      MAX_AGE_SECONDS="$2"
      shift 2
      ;;
    --disk-path)
      DISK_PATH="$2"
      shift 2
      ;;
    --min-free-gb)
      MIN_FREE_GB="$2"
      shift 2
      ;;
    --min-free-pct)
      MIN_FREE_PCT="$2"
      shift 2
      ;;
    --skip-pid-check)
      SKIP_PID_CHECK=1
      shift
      ;;
    --log-dir)
      LOG_DIR="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage
      exit 1
      ;;
  esac
done

ROOT_DIR="$(cd "$ROOT_DIR" && pwd)"
mkdir -p "$LOG_DIR"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Warning: python executable not found or not executable: $PYTHON_BIN" >&2
fi

if [[ ! -x "$BASH_BIN" ]]; then
  echo "Warning: bash executable not found or not executable: $BASH_BIN" >&2
fi

PID_FLAG=""
if [[ "$SKIP_PID_CHECK" -eq 1 ]]; then
  PID_FLAG=" --skip-pid-check"
fi

HEALTH_LINE="${HEALTH_CRON} cd '${ROOT_DIR}' && '${PYTHON_BIN}' scripts/healthcheck.py --max-age-seconds ${MAX_AGE_SECONDS} --active-job-max-age-seconds 7200 --disk-path '${DISK_PATH}' --min-free-gb ${MIN_FREE_GB} --min-free-pct ${MIN_FREE_PCT}${PID_FLAG} >> '${LOG_DIR}/healthcheck.log' 2>&1 # moneyball-healthcheck"
BACKUP_LINE="${BACKUP_CRON} cd '${ROOT_DIR}' && '${BASH_BIN}' scripts/backup.sh >> '${LOG_DIR}/backup.log' 2>&1 # moneyball-backup"

EXISTING_CRON="$(crontab -l 2>/dev/null || true)"

FILTERED_CRON="$(
  printf '%s\n' "$EXISTING_CRON" | awk '
    /moneyball-healthcheck/ { next }
    /moneyball-backup/ { next }
    { print }
  '
)"

NEW_CRON_PAYLOAD="${FILTERED_CRON}"
if [[ -n "$NEW_CRON_PAYLOAD" ]]; then
  NEW_CRON_PAYLOAD+=$'\n'
fi
NEW_CRON_PAYLOAD+="$HEALTH_LINE"
NEW_CRON_PAYLOAD+=$'\n'
NEW_CRON_PAYLOAD+="$BACKUP_LINE"

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "--- Dry Run: New crontab ---"
  printf '%s\n' "$NEW_CRON_PAYLOAD"
  exit 0
fi

printf '%s\n' "$NEW_CRON_PAYLOAD" | crontab -

echo "Installed/updated Moneyball cron jobs:"
echo "- healthcheck: $HEALTH_LINE"
echo "- backup:      $BACKUP_LINE"

echo
echo "Current matching cron entries:"
crontab -l | grep -E 'moneyball-healthcheck|moneyball-backup' || true

