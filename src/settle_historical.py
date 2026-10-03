"""Settle open singles against historical master match results.

The Odds API scores endpoint only covers ~3 days, so old open bets never close.
This module matches bet_on/opponent names to master_matches winners within a
date window and emits settled_bets rows. Unresolvable old parlays/stale singles
can be expired (void, no bankroll impact).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from config import settings
from src.storage import TABLE_MAP, bootstrap_sqlite_from_csv, export_csv, read_frame, use_sqlite_storage, write_frame
from src.utils import clean_player_name


def _print(msg: str) -> None:
    print(f"[settle_historical] {msg}")


def _load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _load_dataset(csv_path: Path, table_key: str) -> pd.DataFrame:
    if use_sqlite_storage():
        return read_frame(TABLE_MAP[table_key])
    return _load_csv(csv_path)


def _save_dataset(df: pd.DataFrame, csv_path: Path, table_key: str) -> None:
    if use_sqlite_storage():
        write_frame(TABLE_MAP[table_key], df)
    export_csv(csv_path, df)


def _load_master_index(
    master_path: Path,
    *,
    min_day: pd.Timestamp | None = None,
    max_day: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Load master match winners. Optional min_day/max_day chunk-filter so we never hold the full 200MB CSV."""
    if not master_path.exists():
        return pd.DataFrame()
    cols = ["match_date", "winner_name", "loser_name", "tourney_name"]
    min_ts = pd.Timestamp(min_day) if min_day is not None else None
    max_ts = pd.Timestamp(max_day) if max_day is not None else None

    chunks: list[pd.DataFrame] = []
    # Chunked read keeps peak RSS bounded when a date window is supplied.
    reader = pd.read_csv(
        master_path,
        low_memory=False,
        usecols=lambda c: c in cols,
        chunksize=100_000 if (min_ts is not None or max_ts is not None) else None,
    )
    if not isinstance(reader, pd.DataFrame):
        for chunk in reader:
            chunk = chunk.copy()
            chunk["match_date"] = pd.to_datetime(chunk["match_date"], errors="coerce")
            chunk = chunk.dropna(subset=["match_date", "winner_name", "loser_name"])
            if min_ts is not None:
                chunk = chunk[chunk["match_date"] >= min_ts]
            if max_ts is not None:
                chunk = chunk[chunk["match_date"] <= max_ts]
            if not chunk.empty:
                chunks.append(chunk)
        master = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame(columns=cols)
    else:
        master = reader.copy()
        master["match_date"] = pd.to_datetime(master["match_date"], errors="coerce")
        master = master.dropna(subset=["match_date", "winner_name", "loser_name"])
        if min_ts is not None:
            master = master[master["match_date"] >= min_ts]
        if max_ts is not None:
            master = master[master["match_date"] <= max_ts]

    if master.empty:
        return master
    master = master.copy()
    master["w"] = master["winner_name"].map(clean_player_name)
    master["l"] = master["loser_name"].map(clean_player_name)
    master["day"] = master["match_date"].dt.normalize()
    return master


def _bet_day(row: pd.Series) -> pd.Timestamp | None:
    for col in ("commence_time", "bet_date", "generated_at"):
        if col not in row.index:
            continue
        dt = pd.to_datetime(row.get(col), errors="coerce", utc=True)
        if pd.notna(dt):
            return dt.tz_convert(None).normalize()
    return None


def resolve_open_bets_from_master(
    open_bets: pd.DataFrame,
    master: pd.DataFrame,
    *,
    day_window: int = 2,
) -> pd.DataFrame:
    if open_bets.empty or master.empty:
        return pd.DataFrame()

    active = open_bets.copy()
    if "status" in active.columns:
        active = active[active["status"].astype(str).str.lower().eq("open")]
    if "event_id" in active.columns:
        active = active[active["event_id"].astype(str).ne("PARLAY")]
    if "type" in active.columns:
        active = active[~active["type"].astype(str).str.contains("Multi|Parlay", case=False, na=False)]
    active = active.dropna(subset=["bet_id", "bet_on"])
    if active.empty:
        return pd.DataFrame()

    # Index master by player pair for speed
    master = master.copy()
    master["pair"] = master.apply(lambda r: tuple(sorted([r["w"], r["l"]])), axis=1)
    by_pair: dict[tuple[str, str], pd.DataFrame] = {
        pair: grp for pair, grp in master.groupby("pair", sort=False)
    }

    rows: list[dict[str, object]] = []
    for _, bet in active.iterrows():
        on = clean_player_name(bet.get("bet_on"))
        opp = clean_player_name(bet.get("opponent"))
        if not on or not opp:
            # try parse "A vs B"
            match = str(bet.get("match", ""))
            if " vs " in match.lower():
                parts = match.split(" vs ")
                if len(parts) == 2:
                    on = on or clean_player_name(parts[0])
                    opp = opp or clean_player_name(parts[1])
        if not on or not opp:
            continue

        day = _bet_day(bet)
        if day is None:
            continue

        pair = tuple(sorted([on, opp]))
        candidates = by_pair.get(pair)
        if candidates is None or candidates.empty:
            continue

        lo = day - pd.Timedelta(days=day_window)
        hi = day + pd.Timedelta(days=day_window)
        window = candidates[(candidates["day"] >= lo) & (candidates["day"] <= hi)]
        if window.empty:
            continue
        # Prefer closest day
        window = window.assign(_dist=(window["day"] - day).abs())
        hit = window.sort_values("_dist").iloc[0]
        winner = str(hit["winner_name"])
        won = clean_player_name(winner) == on
        stake = float(pd.to_numeric(bet.get("stake"), errors="coerce") or 0.0)
        odds = float(pd.to_numeric(bet.get("odds"), errors="coerce") or 0.0)
        payout = round(stake * odds, 2) if won and odds > 1 else 0.0
        rows.append(
            {
                "bet_id": str(bet.get("bet_id")),
                "event_id": str(bet.get("event_id", "")),
                "sport_key": str(bet.get("sport_key", "")),
                "bet_date": str(bet.get("bet_date", "") or ""),
                "commence_time": str(bet.get("commence_time", "") or ""),
                "winner": winner,
                "result": "win" if won else "loss",
                "payout": payout,
                "resolved_at": pd.Timestamp.now("UTC").isoformat(),
                "source": "master_matches_historical",
            }
        )

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).drop_duplicates(subset=["bet_id"], keep="last")


def expire_stale_open_bets(
    open_bets: pd.DataFrame,
    *,
    older_than_days: int = 14,
    expire_parlays: bool = True,
) -> tuple[pd.DataFrame, int]:
    """Mark unresolvable old open bets as expired (void). Returns (open_remaining, n_expired)."""
    if open_bets.empty:
        return open_bets, 0

    df = open_bets.copy()
    if "status" not in df.columns:
        df["status"] = "open"

    now = pd.Timestamp.now("UTC")
    gen = pd.to_datetime(df.get("generated_at"), errors="coerce", utc=True)
    age_days = (now - gen).dt.days
    is_open = df["status"].astype(str).str.lower().eq("open")

    is_parlay = pd.Series(False, index=df.index)
    if "event_id" in df.columns:
        is_parlay = is_parlay | df["event_id"].astype(str).eq("PARLAY")
    if "type" in df.columns:
        is_parlay = is_parlay | df["type"].astype(str).str.contains("Multi|Parlay", case=False, na=False)

    expire_mask = is_open & (age_days.fillna(0) >= older_than_days)
    if expire_parlays:
        expire_mask = expire_mask | (is_open & is_parlay & (age_days.fillna(0) >= 3))

    n = int(expire_mask.sum())
    if n == 0:
        return df, 0

    df.loc[expire_mask, "status"] = "expired"
    df.loc[expire_mask, "expired_at"] = now.isoformat()
    remaining = df[~df["status"].astype(str).str.lower().eq("expired")].copy()
    # Keep expired rows out of open file for cleanliness; bankroll ignores voids
    return remaining, n


def append_settled(resolved: pd.DataFrame, settled_path: Path) -> pd.DataFrame:
    existing = _load_dataset(settled_path, "settled_bets")
    if existing.empty:
        _save_dataset(resolved.copy(), settled_path, "settled_bets")
        return resolved.copy()
    existing = existing.copy()
    existing["bet_id"] = existing["bet_id"].astype(str)
    resolved = resolved.copy()
    resolved["bet_id"] = resolved["bet_id"].astype(str)
    newly = resolved[~resolved["bet_id"].isin(set(existing["bet_id"]))].copy()
    if newly.empty:
        return pd.DataFrame()
    merged = pd.concat([existing, newly], ignore_index=True)
    _save_dataset(merged, settled_path, "settled_bets")
    return newly


def main() -> None:
    parser = argparse.ArgumentParser(description="Historical open-bet settlement from master_matches")
    parser.add_argument("--day-window", type=int, default=2)
    # 5 days keeps current/recent slate but clears stuck opens the API never resolved.
    parser.add_argument("--expire-days", type=int, default=5)
    parser.add_argument("--no-expire", action="store_true")
    parser.add_argument("--apply-bankroll", action="store_true", help="Also run 05_bankroll settle")
    args = parser.parse_args()

    if use_sqlite_storage():
        bootstrap_sqlite_from_csv()

    open_path = settings.open_bets_path
    settled_path = settings.settled_bets_path
    open_bets = _load_dataset(open_path, "open_bets")
    _print(f"Open bets loaded: {len(open_bets)}")

    master = _load_master_index(settings.master_matches_path)
    _print(f"Master match index rows: {len(master)}")

    resolved = resolve_open_bets_from_master(open_bets, master, day_window=args.day_window)
    _print(f"Historically matched: {len(resolved)}")
    newly = pd.DataFrame()
    if not resolved.empty:
        newly = append_settled(resolved, settled_path)
        wins = int((newly["result"] == "win").sum()) if not newly.empty else 0
        losses = int((newly["result"] == "loss").sum()) if not newly.empty else 0
        _print(f"New settled rows: {len(newly)} (wins={wins}, losses={losses})")

    # Apply bankroll/paper BEFORE expiring leftovers so matched opens still settle.
    if args.apply_bankroll:
        import importlib.util

        bankroll_mod_path = ROOT / "src" / "05_bankroll.py"
        spec = importlib.util.spec_from_file_location("bankroll_mod", bankroll_mod_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Cannot load {bankroll_mod_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.settle_bets(settings.bankroll_path, settled_path)
        mod.write_summary(settings.bankroll_path)
        mod.write_daily_accuracy(settings.bankroll_path)
        _print("Bankroll ledger updated from historical settlements")

    if not args.no_expire:
        open_bets = _load_dataset(open_path, "open_bets")
        remaining, n_exp = expire_stale_open_bets(open_bets, older_than_days=args.expire_days)
        if n_exp:
            _save_dataset(remaining, open_path, "open_bets")
            _print(f"Expired stale/unresolvable open bets: {n_exp} (remaining open={len(remaining)})")


if __name__ == "__main__":
    main()
