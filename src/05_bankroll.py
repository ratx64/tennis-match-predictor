from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from config import settings
from src.storage import TABLE_MAP, bootstrap_sqlite_from_csv, export_csv, read_frame, use_sqlite_storage, write_frame
from src.utils import init_bankroll_if_missing


OPEN_BETS_PATH = settings.open_bets_path
SETTLED_BETS_PATH = settings.settled_bets_path
SUMMARY_PATH = settings.data_dir / "bankroll_summary.csv"
DAILY_ACCURACY_PATH = settings.daily_accuracy_path


def _print(msg: str) -> None:
    print(f"[05_bankroll] {msg}")


def _load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        _print(f"CSV is empty: {path}")
        return pd.DataFrame()


def _load_dataset(csv_path: Path, table_key: str) -> pd.DataFrame:
    if use_sqlite_storage():
        return read_frame(TABLE_MAP[table_key])
    return _load_csv(csv_path)


def _save_dataset(df: pd.DataFrame, csv_path: Path, table_key: str) -> None:
    if use_sqlite_storage():
        write_frame(TABLE_MAP[table_key], df)
    export_csv(csv_path, df)


def _current_balance_from_ledger(ledger: pd.DataFrame) -> float:
    if ledger.empty or "balance" not in ledger.columns:
        return float(settings.starting_bankroll)
    last = pd.to_numeric(ledger["balance"], errors="coerce").dropna()
    if last.empty:
        return float(settings.starting_bankroll)
    return float(last.iloc[-1])



def _seed_ledger(starting_balance: float) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "date": pd.Timestamp.now("UTC").strftime("%Y-%m-%d"),
                "bet_id": "BANKROLL_SEED",
                "match": "Initial bankroll",
                "odds": np.nan,
                "stake": 0.0,
                "result": "seed",
                "pnl": 0.0,
                "balance": float(starting_balance),
                "settled_at": pd.Timestamp.now("UTC").isoformat(),
                "notes": "auto-init",
            }
        ]
    )
def _normalize_result(value: str) -> str:
    text = str(value).strip().lower()
    if text in {"win", "won", "w", "1"}:
        return "win"
    if text in {"loss", "lose", "lost", "l", "0"}:
        return "loss"
    if text in {"push", "void", "refund", "draw"}:
        return "push"
    return text


def _derive_bet_date(row: pd.Series) -> str:
    for col in ("bet_date", "generated_at", "commence_time"):
        value = row.get(col)
        dt = pd.to_datetime(value, errors="coerce", utc=True)
        if pd.notna(dt):
            return dt.strftime("%Y-%m-%d")

    bet_id = str(row.get("bet_id", ""))
    m = re.match(r"^(\d{8})", bet_id)
    if m:
        dt = pd.to_datetime(m.group(1), format="%Y%m%d", errors="coerce")
        if pd.notna(dt):
            return dt.strftime("%Y-%m-%d")

    return pd.Timestamp.now("UTC").strftime("%Y-%m-%d")


def register_today_bets(todays_bets_path: Path) -> None:
    todays = _load_csv(todays_bets_path)
    if todays.empty:
        _print("No todays_bets.csv found or file is empty; nothing to register")
        return

    if "bet_id" not in todays.columns:
        todays = todays.copy()
        todays["bet_id"] = [f"{pd.Timestamp.now('UTC').strftime('%Y%m%d')}-{i}" for i in range(len(todays))]

    open_bets = _load_dataset(OPEN_BETS_PATH, "open_bets")
    existing_ids = set(open_bets.get("bet_id", pd.Series(dtype=str)).astype(str).tolist())

    add = todays[~todays["bet_id"].astype(str).isin(existing_ids)].copy()
    if add.empty:
        _print("No new bets to register")
        return

    # Do not re-open the same match/side that is already open (daily re-score
    # otherwise stacks duplicates: Vallejo/Monfils x4, etc.).
    if not open_bets.empty and {"match", "bet_on"}.issubset(open_bets.columns):
        existing_keys = {
            (
                str(m).strip().lower(),
                str(b).strip().lower(),
            )
            for m, b in zip(
                open_bets["match"].astype(str),
                open_bets["bet_on"].astype(str),
                strict=False,
            )
        }
        before = len(add)
        key = add.apply(
            lambda r: (str(r.get("match", "")).strip().lower(), str(r.get("bet_on", "")).strip().lower()),
            axis=1,
        )
        add = add[~key.isin(existing_keys)].copy()
        skipped = before - len(add)
        if skipped:
            _print(f"Skipped {skipped} todays_bets already open (match+bet_on dedupe)")

    # Skip kickoffs already in the past (re-running bankroll must not revive them).
    # commence_time is naive — interpret as scheduler local TZ (Europe/Helsinki).
    if "commence_time" in add.columns and not add.empty:
        now = pd.Timestamp.now("UTC")
        commence = pd.to_datetime(add["commence_time"], errors="coerce")
        try:
            commence = commence.dt.tz_localize(
                settings.scheduler_timezone
                if settings.scheduler_timezone not in {"", "local"}
                else "Europe/Helsinki",
                ambiguous="NaT",
                nonexistent="NaT",
            )
        except (TypeError, AttributeError, ValueError):
            commence = pd.to_datetime(add["commence_time"], errors="coerce", utc=True)
        before = len(add)
        add = add[~(commence.notna() & (commence < now - pd.Timedelta(hours=1)))].copy()
        skipped = before - len(add)
        if skipped:
            _print(f"Skipped {skipped} todays_bets with commence_time already past")

    if add.empty:
        _print("No new bets to register")
        return

    add["status"] = "open"
    add["registered_at"] = pd.Timestamp.now("UTC").isoformat()
    add["bet_date"] = add.apply(_derive_bet_date, axis=1)

    merged = pd.concat([open_bets, add], ignore_index=True)
    _save_dataset(merged, OPEN_BETS_PATH, "open_bets")
    _print(f"Registered open bets: +{len(add)} (total open: {len(merged)})")


def settle_bets(bankroll_path: Path, settled_path: Path) -> None:
    settled = _load_dataset(settled_path, "settled_bets")
    if settled.empty:
        _print("No settled bets file found or file is empty")
        return

    open_bets = _load_dataset(OPEN_BETS_PATH, "open_bets")
    if open_bets.empty:
        _print("No open bets recorded; skipping settlement")
        return

    if "bet_id" not in settled.columns:
        raise ValueError("settled_bets.csv must include bet_id column")

    settled = settled.copy()
    settled["bet_id"] = settled["bet_id"].astype(str)
    if "result" in settled.columns:
        settled["result"] = settled["result"].map(_normalize_result)
    else:
        raise ValueError("settled_bets.csv must include result column (win/loss/push)")

    open_bets = open_bets.copy()
    open_bets["bet_id"] = open_bets["bet_id"].astype(str)

    to_settle = open_bets.merge(
        settled[[c for c in settled.columns if c in {"bet_id", "result", "payout"}]],
        on="bet_id",
        how="inner",
        suffixes=("", "_settled"),
    )

    if to_settle.empty:
        _print("No matching open bets found in settled_bets")
        return

    ledger = _load_dataset(bankroll_path, "bankroll")
    if ledger.empty or "balance" not in ledger.columns:
        init_bankroll_if_missing(bankroll_path, settings.starting_bankroll)
        ledger = _load_csv(bankroll_path)
        if ledger.empty or "balance" not in ledger.columns:
            _print("Ledger missing/empty; re-seeding bankroll ledger")
            ledger = _seed_ledger(settings.starting_bankroll)
        _save_dataset(ledger, bankroll_path, "bankroll")

    current_balance = _current_balance_from_ledger(ledger)
    new_rows: list[dict[str, object]] = []

    for _, row in to_settle.iterrows():
        result = _normalize_result(row.get("result", ""))
        stake = float(pd.to_numeric(row.get("stake"), errors="coerce") or 0.0)
        odds = float(pd.to_numeric(row.get("odds"), errors="coerce") or 0.0)
        payout = pd.to_numeric(row.get("payout"), errors="coerce")

        if pd.notna(payout):
            pnl = float(payout) - stake
        elif result == "win":
            pnl = stake * max(0.0, odds - 1.0)
        elif result == "push":
            pnl = 0.0
        else:
            pnl = -stake

        current_balance += pnl

        new_rows.append(
            {
                "date": _derive_bet_date(row),
                "bet_id": row["bet_id"],
                "match": row.get("match", ""),
                "odds": odds,
                "stake": stake,
                "result": result,
                "pnl": round(pnl, 2),
                "balance": round(current_balance, 2),
                "settled_at": pd.Timestamp.now("UTC").isoformat(),
                "notes": "settled",
            }
        )

    updated_ledger = pd.concat([ledger, pd.DataFrame(new_rows)], ignore_index=True)
    _save_dataset(updated_ledger, bankroll_path, "bankroll")

    settled_ids = set(to_settle["bet_id"].astype(str).tolist())
    remaining_open = open_bets[~open_bets["bet_id"].isin(settled_ids)].copy()
    _save_dataset(remaining_open, OPEN_BETS_PATH, "open_bets")

    _print(f"Settled bets appended: {len(new_rows)}")
    _print(f"Remaining open bets: {len(remaining_open)}")
    append_paper_ledger(to_settle)


def append_paper_ledger(settled_open_rows: pd.DataFrame) -> None:
    """Flat unit paper P&L (1u default) for clean ROI independent of Kelly stakes."""
    if settled_open_rows is None or settled_open_rows.empty:
        return

    path = settings.paper_ledger_path
    existing = _load_csv(path)
    existing_ids = set(existing.get("bet_id", pd.Series(dtype=str)).astype(str).tolist())

    unit = float(settings.paper_unit_stake or 1.0)
    rows: list[dict[str, object]] = []
    for _, row in settled_open_rows.iterrows():
        bet_id = str(row.get("bet_id", ""))
        if not bet_id or bet_id in existing_ids:
            continue
        # Skip parlays in paper ledger
        if str(row.get("event_id", "")) == "PARLAY":
            continue
        if "multi" in str(row.get("type", "")).lower():
            continue

        result = _normalize_result(row.get("result", ""))
        if result not in {"win", "loss", "push"}:
            continue
        odds = float(pd.to_numeric(row.get("odds"), errors="coerce") or 0.0)
        raw_paper = pd.to_numeric(row.get("paper_stake_units"), errors="coerce")
        paper_stake = float(unit if pd.isna(raw_paper) or float(raw_paper) <= 0 else raw_paper)
        if result == "win" and odds > 1:
            pnl = paper_stake * (odds - 1.0)
        elif result == "push":
            pnl = 0.0
        else:
            pnl = -paper_stake

        rows.append(
            {
                "settled_at": pd.Timestamp.now("UTC").isoformat(),
                "bet_id": bet_id,
                "bet_date": _derive_bet_date(row),
                "match": row.get("match", ""),
                "bet_on": row.get("bet_on", ""),
                "odds": odds,
                "our_prob": row.get("our_prob", ""),
                "edge_pct": row.get("edge_pct", ""),
                "result": result,
                "paper_stake_units": paper_stake,
                "paper_pnl_units": round(pnl, 4),
                "source": "paper_unit",
            }
        )

    if not rows:
        return
    out = pd.concat([existing, pd.DataFrame(rows)], ignore_index=True) if not existing.empty else pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    _print(f"Paper ledger appended: +{len(rows)} -> {path}")


def write_summary(bankroll_path: Path) -> None:
    ledger = _load_dataset(bankroll_path, "bankroll")
    if ledger.empty:
        return

    ledger = ledger.copy()
    ledger["stake"] = pd.to_numeric(ledger.get("stake"), errors="coerce").fillna(0)
    ledger["pnl"] = pd.to_numeric(ledger.get("pnl"), errors="coerce").fillna(0)

    settled = ledger[ledger["result"].isin(["win", "loss", "push"])]
    total_staked = float(settled["stake"].sum())
    total_pnl = float(settled["pnl"].sum())
    roi = (total_pnl / total_staked) if total_staked > 0 else 0.0
    win_rate = (settled["result"].eq("win").mean()) if not settled.empty else 0.0

    summary = pd.DataFrame(
        [
            {
                "as_of": pd.Timestamp.now("UTC").isoformat(),
                "current_balance": _current_balance_from_ledger(ledger),
                "total_settled_bets": int(len(settled)),
                "total_staked": round(total_staked, 2),
                "total_pnl": round(total_pnl, 2),
                "roi": round(float(roi), 4),
                "win_rate": round(float(win_rate), 4),
            }
        ]
    )

    _save_dataset(summary, SUMMARY_PATH, "bankroll_summary")
    _print(f"Summary updated -> {SUMMARY_PATH}")


def write_daily_accuracy(bankroll_path: Path) -> None:
    ledger = _load_dataset(bankroll_path, "bankroll")
    if ledger.empty:
        return

    data = ledger.copy()
    data["date"] = pd.to_datetime(data.get("date"), errors="coerce").dt.strftime("%Y-%m-%d")
    data["stake"] = pd.to_numeric(data.get("stake"), errors="coerce").fillna(0.0)
    data["pnl"] = pd.to_numeric(data.get("pnl"), errors="coerce").fillna(0.0)
    data["balance"] = pd.to_numeric(data.get("balance"), errors="coerce")

    settled = data[data["result"].isin(["win", "loss", "push"])].copy()
    if settled.empty:
        return

    grouped = settled.groupby("date", as_index=False).agg(
        total_bets=("result", "size"),
        wins=("result", lambda s: int((s == "win").sum())),
        losses=("result", lambda s: int((s == "loss").sum())),
        pushes=("result", lambda s: int((s == "push").sum())),
        total_staked=("stake", "sum"),
        pnl=("pnl", "sum"),
    )
    grouped["decisions"] = grouped["wins"] + grouped["losses"]
    grouped["accuracy"] = np.where(grouped["decisions"] > 0, grouped["wins"] / grouped["decisions"], np.nan)
    grouped["roi"] = np.where(grouped["total_staked"] > 0, grouped["pnl"] / grouped["total_staked"], np.nan)
    grouped = grouped.drop(columns=["decisions"])

    balance_end = data.dropna(subset=["date", "balance"]).groupby("date", as_index=False).tail(1)[["date", "balance"]]
    balance_end = balance_end.rename(columns={"balance": "ending_balance"})
    grouped = grouped.merge(balance_end, on="date", how="left")
    grouped = grouped.sort_values("date").reset_index(drop=True)

    _save_dataset(grouped, DAILY_ACCURACY_PATH, "daily_accuracy")
    _print(f"Daily accuracy updated -> {DAILY_ACCURACY_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Bankroll and bet ledger manager")
    parser.add_argument("--bankroll", type=str, default=str(settings.bankroll_path))
    parser.add_argument("--todays-bets", type=str, default=str(settings.todays_bets_path))
    parser.add_argument("--settled", type=str, default=str(SETTLED_BETS_PATH))
    parser.add_argument("--init-only", action="store_true", help="Initialize bankroll file and exit")
    args = parser.parse_args()

    bankroll_path = Path(args.bankroll)
    init_bankroll_if_missing(bankroll_path, settings.starting_bankroll)

    if use_sqlite_storage():
        bootstrap_sqlite_from_csv()
        _print(f"Storage backend: sqlite -> {settings.sqlite_path}")
    else:
        _print("Storage backend: csv")

    _print(f"Bankroll file ready -> {bankroll_path}")

    if args.init_only:
        write_summary(bankroll_path)
        write_daily_accuracy(bankroll_path)
        return

    register_today_bets(Path(args.todays_bets))
    settle_bets(bankroll_path, Path(args.settled))
    write_summary(bankroll_path)
    write_daily_accuracy(bankroll_path)


if __name__ == "__main__":
    main()


