from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from config import settings

TABLE_MAP = {
    "bankroll": "bankroll_ledger",
    "open_bets": "open_bets",
    "settled_bets": "settled_bets",
    "bankroll_summary": "bankroll_summary",
    "daily_accuracy": "daily_accuracy",
    "prediction_history": "prediction_history",
}

CSV_SEED_MAP = {
    TABLE_MAP["bankroll"]: settings.bankroll_path,
    TABLE_MAP["open_bets"]: settings.open_bets_path,
    TABLE_MAP["settled_bets"]: settings.settled_bets_path,
    TABLE_MAP["bankroll_summary"]: settings.data_dir / "bankroll_summary.csv",
    TABLE_MAP["daily_accuracy"]: settings.daily_accuracy_path,
    TABLE_MAP["prediction_history"]: settings.prediction_history_path,
}


def use_sqlite_storage() -> bool:
    return settings.storage_backend == "sqlite"


def _connect() -> sqlite3.Connection:
    settings.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(settings.sqlite_path)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    cur = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name = ? LIMIT 1",
        (table_name,),
    )
    return cur.fetchone() is not None


def _safe_read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        return pd.DataFrame()


def bootstrap_sqlite_from_csv() -> None:
    if not use_sqlite_storage():
        return

    with _connect() as conn:
        for table_name, csv_path in CSV_SEED_MAP.items():
            if _table_exists(conn, table_name):
                continue

            df = _safe_read_csv(csv_path)
            if df.empty and len(df.columns) == 0:
                continue

            df.to_sql(table_name, conn, if_exists="replace", index=False)


def read_frame(table_name: str) -> pd.DataFrame:
    if not use_sqlite_storage():
        return pd.DataFrame()

    with _connect() as conn:
        if not _table_exists(conn, table_name):
            return pd.DataFrame()
        return pd.read_sql_query(f"SELECT * FROM {table_name}", conn)


def write_frame(table_name: str, df: pd.DataFrame) -> None:
    if not use_sqlite_storage():
        return

    with _connect() as conn:
        df.to_sql(table_name, conn, if_exists="replace", index=False)


def export_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
