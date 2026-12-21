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

    # Upstream tennis_atp was removed from GitHub (404). Keep the original URL
    # first for recovery if it returns, then known Sackmann-format mirrors.
    sackmann_repo_url: str = os.getenv(
        "SACKMANN_REPO_URL",
        "https://github.com/JeffSackmann/tennis_atp.git",
    ).strip()
    sackmann_repo_urls: tuple[str, ...] = tuple(
        u.strip()
        for u in os.getenv(
            "SACKMANN_REPO_URLS",
            ",".join(
                [
                    "https://github.com/JeffSackmann/tennis_atp.git",
                    "https://github.com/farhadGithub/tennis-atp-data.git",
                ]
            ),
        ).split(",")
        if u.strip()
    )
    sackmann_local_dir: Path = data_dir / "tennis_atp"
    # Live-updated ATP match CSVs (Sackmann-compatible schema, minor extras).
    # GitHub TML-Database/2026.csv froze in January; stats.tennismylife.org
    # keeps the current season (Paris Masters / ATP Finals landed 2026-12-09).
    tml_raw_base_url: str = os.getenv(
        "TML_RAW_BASE_URL",
        "https://stats.tennismylife.org/data",
    ).strip().rstrip("/")
    tml_raw_base_urls: tuple[str, ...] = tuple(
        u.strip().rstrip("/")
        for u in os.getenv(
            "TML_RAW_BASE_URLS",
            ",".join(
                [
                    "https://stats.tennismylife.org/data",
                    "https://raw.githubusercontent.com/Tennismylife/TML-Database/master",
                ]
            ),
        ).split(",")
        if u.strip()
    )
    tml_overlay_years: int = int(os.getenv("TML_OVERLAY_YEARS", "3"))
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
    prediction_history_path: Path = data_dir / "prediction_history.csv"
    sqlite_path: Path = project_root / os.getenv("SQLITE_DB_PATH", "data/moneyball.db")

    model_artifact_path: Path = models_dir / "xgboost_model.joblib"
    surface_elo_path: Path = models_dir / "surface_elo.pkl"
    metrics_path: Path = models_dir / "training_metrics.json"

    odds_api_key: str = os.getenv("ODDS_API_KEY", "").strip()
    odds_api_base: str = "https://api.the-odds-api.com/v4"
    # Empty default = auto-pick a small set of *active* ATP singles keys from /sports.
    # WTA/doubles/outrights are dropped. Pin with ODDS_SPORTS=tennis_atp_us_open.
    odds_sports: tuple[str, ...] = tuple(
        s.strip()
        for s in os.getenv("ODDS_SPORTS", "").split(",")
        if s.strip()
    )
    # One region per request is enough for value spotting and halves payload size.
    odds_regions: str = os.getenv("ODDS_REGIONS", "eu").strip() or "eu"
    odds_markets: str = os.getenv("ODDS_MARKETS", "h2h").strip() or "h2h"
    # Free Starter plan = 500 credits/month (https://the-odds-api.com/#get-access).
    # Prefer ODDS_MONTHLY_BUDGET; ODDS_DAILY_BUDGET kept as legacy alias.
    odds_monthly_budget: int = int(
        os.getenv("ODDS_MONTHLY_BUDGET", os.getenv("ODDS_DAILY_BUDGET", "480"))
    )
    odds_daily_budget: int = odds_monthly_budget  # legacy alias used by older code paths
    odds_daily_soft_cap: int = int(os.getenv("ODDS_DAILY_SOFT_CAP", "12"))
    odds_reserve_for_settle: int = int(os.getenv("ODDS_RESERVE_FOR_SETTLE", "60"))
    odds_max_sport_pulls_per_run: int = int(os.getenv("ODDS_MAX_SPORT_PULLS_PER_RUN", "2"))
    odds_sports_cache_hours: float = float(os.getenv("ODDS_SPORTS_CACHE_HOURS", "72"))
    odds_min_hours_between_odds_pulls: float = float(
        os.getenv("ODDS_MIN_HOURS_BETWEEN_ODDS_PULLS", "20")
    )
    odds_discover_sports: bool = os.getenv("ODDS_DISCOVER_SPORTS", "1").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }

    # Tightened after full-threshold backtest: every prior filter had negative flat ROI.
    # Paper-trade with these constraints; re-evaluate after 100+ settled unit bets.
    # Tuned after market-residual walk-forward (odds-only history):
    # cells with edge>=0.10 showed positive flat ROI CI (small n — still paper).
    min_value_prob: float = float(os.getenv("MIN_VALUE_PROB", "0.60"))
    max_value_prob: float = float(os.getenv("MAX_VALUE_PROB", "0.99"))
    min_edge: float = float(os.getenv("MIN_EDGE", "0.10"))
    parlay_min_edge: float = float(os.getenv("PARLAY_MIN_EDGE", "0.12"))
    enable_parlays: bool = os.getenv("ENABLE_PARLAYS", "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    max_bet_odds: float = float(os.getenv("MAX_BET_ODDS", "2.50"))
    min_bet_odds: float = float(os.getenv("MIN_BET_ODDS", "1.40"))
    # Flat 1-unit paper ledger (independent of Kelly bankroll) for clean ROI.
    paper_unit_stake: float = float(os.getenv("PAPER_UNIT_STAKE", "1.0"))
    paper_ledger_path: Path = data_dir / os.getenv("PAPER_LEDGER_FILE", "paper_ledger.csv")
    kelly_fraction: float = float(os.getenv("KELLY_FRACTION", "0.10"))
    min_stake: float = float(os.getenv("MIN_STAKE", "5.0"))
    max_stake: float = float(os.getenv("MAX_STAKE", "25.0"))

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
