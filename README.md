# Moneyball Tennis BetBot v2.0

Turnkey pipeline for:

- historical ATP match ingestion (Sackmann + optional Kaggle)
- historical odds merge (tennis-data.co.uk)
- feature engineering (surface Elo + rolling form + H2H/fatigue)
- weekly probability model training
- daily value-bet filtering against live bookie odds
- bankroll logging + Streamlit dashboard

## Quick Start

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set `.env` values:

```env
KAGGLE_USERNAME=...
KAGGLE_KEY=...
ODDS_API_KEY=...
STARTING_BANKROLL=100
MORNING_RUN_TIME=06:30
EOD_SETTLE_TIME=23:30
SETTLE_DAYS_FROM=3

# Storage backend (recommended for 24/7 VPS)
STORAGE_BACKEND=sqlite
SQLITE_DB_PATH=data/moneyball.db

# Optional scheduler controls (24/7 mode)
SCHEDULER_TIMEZONE=Europe/Helsinki
SCHEDULER_POLL_SECONDS=20
SCHEDULER_GRACE_MINUTES=240
SCHEDULER_TRAIN_MODE=weekly
SCHEDULER_BACKTEST_MODE=weekly
WEEKLY_MODEL_DAY=sun
SCHEDULER_STEP_RETRIES=2
SCHEDULER_STEP_RETRY_DELAY_SECONDS=20
SCHEDULER_STEP_TIMEOUT_SECONDS=5400

# Monitoring thresholds (used by scripts/healthcheck.py)
MONITOR_DISK_PATH=.
MONITOR_MIN_FREE_GB=2
MONITOR_MIN_FREE_PCT=10

# Telegram notifications
TELEGRAM_BOT_TOKEN=...
TELEGRAM_CHAT_ID=...
TELEGRAM_MESSAGE_THREAD_ID=
TELEGRAM_NOTIFY_LEVEL=morning_digest
```

Run first full pipeline:

```bash
python src/01_data_pull.py
python src/02_features.py
python src/03_train.py
python src/04_predict_value.py
python src/05_bankroll.py --init-only
```

Run dashboard:

```bash
streamlit run dashboard.py
```

## Walk-Forward Backtest

Run full backtest with threshold sweep and report artifacts:

```bash
python src/06_backtest.py
```

Outputs are saved under `data/backtest/`:

- `backtest_summary.json`
- `threshold_sweep.csv`
- `best_bets.csv`
- `equity_curve.png`
- `calibration_curve.png`

## 24/7 Automation (Daily + Weekly)

The scheduler runs as a resilient daemon with:

- single-instance lock protection
- persistent state (`logs/scheduler_state.json`)
- heartbeat file (`logs/scheduler_heartbeat.json`)
- rotating logs (`logs/scheduler.log`)
- retry + timeout controls per step
- missed-run catch-up within grace window

Direct run:

```bash
python src/08_scheduler.py
```

Manual supervised launcher (mainly for non-systemd environments):

```bash
./run_scheduler.sh
```

Windows:

```powershell
.\run_scheduler.ps1
```

Useful scheduler flags:

```bash
python src/08_scheduler.py \
  --timezone Europe/Helsinki \
  --train-mode weekly \
  --backtest-mode weekly \
  --weekly-day sun \
  --telegram-notify-level morning_digest
```

Run one job immediately:

```bash
python src/08_scheduler.py --run-once morning
python src/08_scheduler.py --run-once eod
```

## Telegram Notifications

Scheduler supports these Telegram modes:

- `TELEGRAM_NOTIFY_LEVEL=off`: no Telegram alerts.
- `TELEGRAM_NOTIFY_LEVEL=failures`: failed jobs only.
- `TELEGRAM_NOTIFY_LEVEL=jobs`: startup + success/failure for all jobs.
- `TELEGRAM_NOTIFY_LEVEL=morning_digest`: morning success digest + all failures (no startup/eod success noise).

Setup:

1. Create a bot with `@BotFather` and copy the bot token.
2. Start a chat with your bot (or add it to a group) and send one message.
3. Open `https://api.telegram.org/bot<YOUR_BOT_TOKEN>/getUpdates` and copy `message.chat.id` as `TELEGRAM_CHAT_ID`.
4. If you use Telegram Topics, copy `message.message_thread_id` as `TELEGRAM_MESSAGE_THREAD_ID`.
5. Put values in `.env` and set `TELEGRAM_NOTIFY_LEVEL`.

Note: you do not need to create an app at `https://my.telegram.org/apps` for this bot notification flow.
Quick test:

```bash
python src/test_telegram.py
```

## Production Service Setup

### Ubuntu/Linux (systemd, recommended for VPS)

Install and start as a system service:

```bash
sudo bash install_systemd_scheduler.sh
```

Optional arguments:

```bash
sudo bash install_systemd_scheduler.sh moneyball-tennis-scheduler your-linux-user
```

Check logs:

```bash
journalctl -u moneyball-tennis-scheduler -f
```

This installer uses `run_scheduler_service.sh` (single process) and lets `systemd` handle restarts.

### Windows (Scheduled Task)

Install startup task with restart policy:

```powershell
.\install_windows_scheduler_task.ps1 -StartNow
```

Defaults to running as `SYSTEM` for unattended operation.

Optional:

```powershell
.\install_windows_scheduler_task.ps1 -UseCurrentUser -StartNow
.\uninstall_windows_scheduler_task.ps1
```

## Go-Live Hardening

Healthcheck script:

```bash
python scripts/healthcheck.py --max-age-seconds 900 --disk-path . --min-free-gb 2 --min-free-pct 10
```

Backup script:

```bash
bash scripts/backup.sh
```

Install/update both cron jobs (healthcheck + backup) in one command:

```bash
bash scripts/install_ops_cron.sh
```

Cron installer options:

- `--health-cron "*/5 * * * *"` (default)
- `--backup-cron "30 2 * * *"` (default)
- `--max-age-seconds 900` (default)
- `--disk-path /opt/moneyball-tennis-bets` (default: project root)
- `--min-free-gb 2` and `--min-free-pct 10` (defaults)
- `--skip-pid-check` if your runtime cannot validate `os.kill(pid, 0)` reliably
- `--dry-run` to preview crontab changes

Backup script options:
- `RETENTION_DAYS=14` (default)
- `BACKUP_ROOT=/path/to/backups` (default: `./backups`)
- `INCLUDE_ENV=1` to include `.env` in archive (default is excluded)

Full production checklist:

- [docs/DEPLOY_CHECKLIST.md](docs/DEPLOY_CHECKLIST.md)

## Daily/Manual Helpers

Midnight spillover handling:

- End-of-day settlement runs at `EOD_SETTLE_TIME`.
- Morning pipeline starts with an overnight settlement pass.
- `SETTLE_DAYS_FROM` controls how many days of score history are checked each pass.

Manual split-run helpers:

```powershell
.\run_morning.ps1
.\run_eod.ps1
```

## Settlement Workflow

1. `src/04_predict_value.py` writes `todays_bets.csv`.
2. `src/05_bankroll.py` registers those bets into the `open_bets` store (SQLite when `STORAGE_BACKEND=sqlite`, with CSV snapshot export to `data/open_bets.csv`).
3. Auto-settle completed matches from The Odds API scores endpoint:

```bash
python src/07_auto_settle.py --days-from 2
```

4. Apply settlement + refresh summaries:

```bash
python src/05_bankroll.py
```

Bankroll ledger/state is persisted in `data/moneyball.db` when SQLite mode is enabled (plus CSV snapshots such as `bankroll.csv` and `data/daily_accuracy.csv` for easy inspection).
Daily accuracy tracking is saved to `data/daily_accuracy.csv`.

## Files

- `src/01_data_pull.py`: data ingestion and merge
- `src/02_features.py`: feature generation + player state
- `src/03_train.py`: model training/calibration
- `src/04_predict_value.py`: upcoming scoring + value selection + staking
- `src/05_bankroll.py`: open/settled bet and bankroll management
- `src/06_backtest.py`: walk-forward backtest and calibration artifacts
- `src/07_auto_settle.py`: end-of-day auto result resolution from Odds API scores
- `src/storage.py`: SQLite storage adapter and CSV bootstrap/snapshot helpers
- `src/08_scheduler.py`: resilient 24/7 scheduler (daily pipelines + weekly controls + Telegram)
- `src/notifications.py`: Telegram notifier utility
- `src/test_telegram.py`: one-off Telegram notification tester
- `run_scheduler.ps1` / `run_scheduler.sh`: supervised launchers with restart backoff
- `run_scheduler_service.sh`: single-process launcher for systemd
- `install_windows_scheduler_task.ps1`: Windows Scheduled Task installer
- `install_systemd_scheduler.sh`: Linux systemd installer
- `scripts/healthcheck.py`: scheduler heartbeat/job-status health probe
- `scripts/backup.sh`: tar+checksum backup with retention pruning
- `scripts/install_ops_cron.sh`: idempotent cron installer for healthcheck + backup
- `docs/DEPLOY_CHECKLIST.md`: Ubuntu VPS go-live checklist
- `dashboard.py`: Streamlit UI
- `backtest.ipynb`: walk-forward ROI starter notebook


















