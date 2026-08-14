# Deploy Checklist (Ubuntu VPS)

Use this checklist for first production go-live.

## 1. Server Prep

- [ ] Update system packages.
- [ ] Install Python, venv, and build essentials if needed.
- [ ] Create a dedicated app user (recommended).
- [ ] Clone repo to a stable path (example: `/opt/moneyball-tennis-bets`).

## 2. App Setup

- [ ] Create virtualenv and install requirements:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

- [ ] Create `.env` from `.env.example`.
- [ ] Set production values for API keys and schedule times.
- [ ] Set persistent storage and monitoring defaults:

```env
STORAGE_BACKEND=sqlite
SQLITE_DB_PATH=data/moneyball.db
MONITOR_DISK_PATH=.
MONITOR_MIN_FREE_GB=2
MONITOR_MIN_FREE_PCT=10
```

- [ ] Set Telegram vars and verify:

```bash
python src/test_telegram.py
```

## 3. Functional Smoke Tests

- [ ] Run bankroll step:

```bash
python src/05_bankroll.py
```

- [ ] Run scheduler one-shot tests:

```bash
python src/08_scheduler.py --run-once morning
python src/08_scheduler.py --run-once eod
```

## 4. Install 24/7 Service

- [ ] Install and start systemd unit:

```bash
sudo bash install_systemd_scheduler.sh
```

- [ ] Confirm running status:

```bash
systemctl status moneyball-tennis-scheduler --no-pager
journalctl -u moneyball-tennis-scheduler -f
```

## 5. Health Monitoring

- [ ] Validate healthcheck script:

```bash
python scripts/healthcheck.py --max-age-seconds 900 --disk-path . --min-free-gb 2 --min-free-pct 10
```

- [ ] Install/update ops cron jobs (healthcheck + backup):

```bash
bash scripts/install_ops_cron.sh
```

- [ ] Optional: preview cron changes first:

```bash
bash scripts/install_ops_cron.sh --dry-run
```

- [ ] Optional: custom schedules and thresholds:

```bash
bash scripts/install_ops_cron.sh --health-cron "*/5 * * * *" --backup-cron "30 2 * * *" --max-age-seconds 900 --min-free-gb 3 --min-free-pct 15
```

## 6. Backups

- [ ] Run backup once manually:

```bash
bash scripts/backup.sh
```

- [ ] Verify archive creation in `backups/`.
- [ ] Verify prune policy (default 14 days).
- [ ] Verify SQLite DB is included (default `data/moneyball.db` is under `data/`).

## 7. Security

- [ ] Confirm `.env` permissions are strict (example: `chmod 600 .env`).
- [ ] Confirm secrets are not committed.
- [ ] Rotate any keys that were ever exposed.

## 8. Final Acceptance

- [ ] Telegram startup message received after service restart.
- [ ] Morning and EOD jobs complete without manual intervention.
- [ ] Healthcheck stays green for 24 hours.
- [ ] Backup job produces archives and checksums.
