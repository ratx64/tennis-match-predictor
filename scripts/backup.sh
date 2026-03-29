#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

BACKUP_ROOT="${BACKUP_ROOT:-${ROOT_DIR}/backups}"
RETENTION_DAYS="${RETENTION_DAYS:-14}"
INCLUDE_ENV="${INCLUDE_ENV:-0}"

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
HOST="$(hostname)"
BASENAME="moneyball_${HOST}_${STAMP}"
ARCHIVE_PATH="${BACKUP_ROOT}/${BASENAME}.tar.gz"
CHECKSUM_PATH="${ARCHIVE_PATH}.sha256"

mkdir -p "$BACKUP_ROOT"

INCLUDE_PATHS=(
  "data"
  "models"
  "logs/scheduler_state.json"
  "logs/scheduler_heartbeat.json"
  "bankroll.csv"
  "todays_bets.csv"
)

if [[ "$INCLUDE_ENV" == "1" ]]; then
  INCLUDE_PATHS+=(".env")
fi

EXISTING_PATHS=()
for rel in "${INCLUDE_PATHS[@]}"; do
  if [[ -e "$rel" ]]; then
    EXISTING_PATHS+=("$rel")
  fi
done

if [[ ${#EXISTING_PATHS[@]} -eq 0 ]]; then
  echo "No backup sources found. Nothing to archive."
  exit 1
fi

tar -czf "$ARCHIVE_PATH" "${EXISTING_PATHS[@]}"
sha256sum "$ARCHIVE_PATH" > "$CHECKSUM_PATH"

find "$BACKUP_ROOT" -type f -name 'moneyball_*.tar.gz' -mtime "+${RETENTION_DAYS}" -delete
find "$BACKUP_ROOT" -type f -name 'moneyball_*.tar.gz.sha256' -mtime "+${RETENTION_DAYS}" -delete

echo "Backup created: $ARCHIVE_PATH"
echo "Checksum: $CHECKSUM_PATH"
