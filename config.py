from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    project_root: Path = Path(__file__).resolve().parent
    data_dir: Path = project_root / "data"
    models_dir: Path = project_root / "models"
    src_dir: Path = project_root / "src"

    sackmann_repo_url: str = "https://github.com/JeffSackmann/tennis_atp.git"
    sackmann_local_dir: Path = data_dir / "tennis_atp"
    kaggle_dataset: str = "dissfya/atp-tennis-2000-2023daily-pull"
    kaggle_download_dir: Path = data_dir / "kaggle_download"

    master_matches_path: Path = data_dir / "master_matches.csv"
    model_matches_path: Path = data_dir / "model_matches.csv"
    player_state_path: Path = data_dir / "player_surface_state.csv"
    upcoming_path: Path = data_dir / "upcoming.csv"
    todays_bets_path: Path = project_root / "todays_bets.csv"
    bankroll_path: Path = project_root / "bankroll.csv"
    logs_dir: Path = project_root / "logs"
    open_bets_path: Path = data_dir / "open_bets.csv"
    settled_bets_path: Path = data_dir / "settled_bets.csv"
    daily_accuracy_path: Path = data_dir / "daily_accuracy.csv"
    sqlite_path: Path = project_root / os.getenv("SQLITE_DB_PATH", "data/moneyball.db")

    model_artifact_path: Path = models_dir / "xgboost_model.joblib"
    surface_elo_path: Path = models_dir / "surface_elo.pkl"
    metrics_path: Path = models_dir / "training_metrics.json"

    odds_api_key: str = os.getenv("ODDS_API_KEY", "").strip()
    odds_api_base: str = "https://api.the-odds-api.com/v4"
    odds_sports: tuple[str, ...] = ("tennis_atp", "tennis_wta")
    odds_regions: str = "eu,us"
    odds_markets: str = "h2h"

    min_value_prob: float = 0.60
    max_value_prob: float = 0.75
    min_edge: float = 0.04
    parlay_min_edge: float = 0.06
    kelly_fraction: float = 0.25
    min_stake: float = 5.0
    max_stake: float = 100.0

    starting_bankroll: float = float(os.getenv("STARTING_BANKROLL", "100"))
    morning_run_time: str = os.getenv("MORNING_RUN_TIME", "06:30")
    eod_settle_time: str = os.getenv("EOD_SETTLE_TIME", "23:30")
    settle_days_from: int = int(os.getenv("SETTLE_DAYS_FROM", "3"))

    scheduler_timezone: str = os.getenv("SCHEDULER_TIMEZONE", "local").strip() or "local"
    scheduler_poll_seconds: int = int(os.getenv("SCHEDULER_POLL_SECONDS", "20"))
    scheduler_grace_minutes: int = int(os.getenv("SCHEDULER_GRACE_MINUTES", "240"))
    scheduler_train_mode: str = os.getenv("SCHEDULER_TRAIN_MODE", "weekly").strip().lower()
    scheduler_backtest_mode: str = os.getenv("SCHEDULER_BACKTEST_MODE", "weekly").strip().lower()
    weekly_model_day: str = os.getenv("WEEKLY_MODEL_DAY", "sun").strip().lower()
    scheduler_step_retries: int = int(os.getenv("SCHEDULER_STEP_RETRIES", "2"))
    scheduler_step_retry_delay_seconds: int = int(os.getenv("SCHEDULER_STEP_RETRY_DELAY_SECONDS", "20"))
    scheduler_step_timeout_seconds: int = int(os.getenv("SCHEDULER_STEP_TIMEOUT_SECONDS", "5400"))
    storage_backend: str = os.getenv("STORAGE_BACKEND", "sqlite").strip().lower()
    monitor_disk_path: Path = project_root / os.getenv("MONITOR_DISK_PATH", ".")
    monitor_min_free_gb: float = float(os.getenv("MONITOR_MIN_FREE_GB", "2"))
    monitor_min_free_pct: float = float(os.getenv("MONITOR_MIN_FREE_PCT", "10"))

    telegram_bot_token: str = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    telegram_chat_id: str = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    telegram_message_thread_id: str = os.getenv("TELEGRAM_MESSAGE_THREAD_ID", "").strip()
    telegram_notify_level: str = os.getenv("TELEGRAM_NOTIFY_LEVEL", "failures").strip().lower()


settings = Settings()
