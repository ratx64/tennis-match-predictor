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

python src/07_auto_settle.py --days-from "${SETTLE_DAYS_FROM:-3}"
python src/05_bankroll.py

python src/01_data_pull.py
python src/02_features.py
python src/03_train.py --weekly
python src/04_predict_value.py
python src/05_bankroll.py

if [ -f "todays_bets.csv" ]; then
  cat "todays_bets.csv"
else
  echo "todays_bets.csv not found"
fi
