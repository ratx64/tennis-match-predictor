"""Settle open singles against historical master match results.

The Odds API scores endpoint only covers ~3 days, so old open bets never close.
This module matches bet_on/opponent names to master_matches winners within a
date window and emits settled_bets rows. Unresolvable old parlays/stale singles
can be expired (void, no bankroll impact).
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from config import settings
from src.storage import TABLE_MAP, bootstrap_sqlite_from_csv, export_csv, read_frame, use_sqlite_storage, write_frame
from src.utils import clean_player_name

# TML/Sackmann tourney_date is often the Monday of the event. A Masters or
# ATP Finals week runs about 7 days past that date, so ±2 missed later rounds.
DEFAULT_DAY_WINDOW = 8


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
    for col in ("commence_time", "bet_date", "prediction_date", "generated_at"):
        if col not in row.index:
            continue
        dt = pd.to_datetime(row.get(col), errors="coerce", utc=True)
        if pd.notna(dt):
            return dt.tz_convert(None).normalize()
    return None


_ABBREV_NAME_RE = re.compile(r"^(?P<last>.+?)\s+(?P<initials>(?:[A-Za-z]\.){1,3})$")


def _name_tokens(value: str | float | None) -> list[str]:
    return [part for part in clean_player_name(value).split() if part]


def _abbrev_parts(value: str | float | None) -> tuple[list[str], list[str]] | None:
    """Split a tennis-data name like 'Auger-Aliassime F.' or 'Cerundolo J.M.'."""
    text = re.sub(r"\s+", " ", str(value or "").strip())
    match = _ABBREV_NAME_RE.match(text)
    if match is None:
        return None
    last = _name_tokens(match.group("last"))
    initials = [char.lower() for char in match.group("initials") if char.isalpha()]
    if not last or not initials:
        return None
    return last, initials


def _same_player(left: str | float | None, right: str | float | None) -> bool:
    """True when a full Odds API name and a 'Last F.' master name are the same player."""
    cleaned_left = clean_player_name(left)
    cleaned_right = clean_player_name(right)
    if not cleaned_left or not cleaned_right:
        return False
    if cleaned_left == cleaned_right:
        return True
    for raw, other in ((left, right), (right, left)):
        parsed = _abbrev_parts(raw)
        if parsed is None:
            continue
        last, initials = parsed
        tokens = _name_tokens(other)
        if len(tokens) <= len(last):
            continue
        if tokens[-len(last) :] != last:
            continue
        given = tokens[: -len(last)]
        if len(initials) > len(given):
            continue
        if all(name.startswith(initial) for name, initial in zip(given, initials)):
            return True
    return False


def _same_pair(
    bet_on: str | float | None,
    opponent: str | float | None,
    winner: str | float | None,
    loser: str | float | None,
) -> bool:
    return (
        _same_player(bet_on, winner) and _same_player(opponent, loser)
    ) or (
        _same_player(bet_on, loser) and _same_player(opponent, winner)
    )


def _open_bet_day_bounds(
    open_bets: pd.DataFrame, day_window: int
) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """Inclusive master-match window around open bets. None when no bet has a date.

    The upper bound is the end of the last calendar day so a dated match later
    that day is not dropped by a midnight comparison.
    """
    if open_bets.empty:
        return None
    days: list[pd.Timestamp] = []
    for _, row in open_bets.iterrows():
        day = _bet_day(row)
        if day is not None:
            days.append(day)
    if not days:
        return None
    window = pd.Timedelta(days=max(int(day_window), 0))
    start = (min(days) - window).normalize()
    end = (max(days) + window).normalize() + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
    return start, end


def resolve_open_bets_from_master(
    open_bets: pd.DataFrame,
    master: pd.DataFrame,
    *,
    day_window: int = DEFAULT_DAY_WINDOW,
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

    rows: list[dict[str, object]] = []
    for _, bet in active.iterrows():
        on_raw = str(bet.get("bet_on") or "").strip()
        opp_raw = str(bet.get("opponent") or "").strip()
        if not on_raw or not opp_raw:
            match = str(bet.get("match", ""))
            if " vs " in match.lower():
                parts = match.split(" vs ")
                if len(parts) == 2:
                    on_raw = on_raw or parts[0].strip()
                    opp_raw = opp_raw or parts[1].strip()
        if not _name_tokens(on_raw) or not _name_tokens(opp_raw):
            continue

        day = _bet_day(bet)
        if day is None:
            continue

        lo = day - pd.Timedelta(days=day_window)
        hi = day + pd.Timedelta(days=day_window)
        window = master[(master["day"] >= lo) & (master["day"] <= hi)]
        if window.empty:
            continue
        matched_rows = [
            row
            for row in window.to_dict(orient="records")
            if _same_pair(on_raw, opp_raw, row.get("winner_name"), row.get("loser_name"))
        ]
        if not matched_rows:
            continue
        matched = pd.DataFrame(matched_rows)
        matched = matched.assign(_dist=(pd.to_datetime(matched["day"]) - day).abs())
        hit = matched.sort_values("_dist").iloc[0]
        winner = str(hit["winner_name"])
        won = _same_player(on_raw, winner)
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


def _prepare_master_for_match(master: pd.DataFrame) -> pd.DataFrame:
    if master.empty:
        return master
    out = master.copy()
    if "w" not in out.columns:
        out["w"] = out["winner_name"].map(clean_player_name)
    if "l" not in out.columns:
        out["l"] = out["loser_name"].map(clean_player_name)
    if "day" not in out.columns:
        out["day"] = pd.to_datetime(out.get("match_date"), errors="coerce").dt.normalize()
    return out.dropna(subset=["day", "winner_name", "loser_name"])


def resolve_predictions_from_master(
    history: pd.DataFrame,
    master: pd.DataFrame,
    *,
    day_window: int = DEFAULT_DAY_WINDOW,
) -> pd.DataFrame:
    """Match pending ATP predictions to master_matches winners.

    Winner is emitted as the prediction's p1/p2 string so apply_winners_to_history
    can compare it to predicted_winner without Last-F. vs full-name mismatch.
    WTA rows are skipped: master_matches is ATP (Sackmann/TML).
    """
    if history.empty or master.empty or "prediction_id" not in history.columns:
        return pd.DataFrame()

    pending = history.copy()
    if "result" in pending.columns:
        pending = pending[pending["result"].fillna("pending").astype(str).str.lower().eq("pending")]
    if pending.empty:
        return pd.DataFrame()
    if "sport_key" in pending.columns:
        is_wta = pending["sport_key"].astype(str).str.contains("wta", case=False, na=False)
        pending = pending[~is_wta]
    pending = pending.dropna(subset=["prediction_id"])
    if pending.empty:
        return pd.DataFrame()

    master = _prepare_master_for_match(master)
    if master.empty:
        return pd.DataFrame()

    rows: list[dict[str, object]] = []
    for _, pred in pending.iterrows():
        p1 = str(pred.get("p1") or "").strip()
        p2 = str(pred.get("p2") or "").strip()
        if not _name_tokens(p1) or not _name_tokens(p2):
            continue
        day = _bet_day(pred)
        if day is None:
            continue
        lo = day - pd.Timedelta(days=day_window)
        hi = day + pd.Timedelta(days=day_window)
        window = master[(master["day"] >= lo) & (master["day"] <= hi)]
        if window.empty:
            continue
        matched_rows = [
            row
            for row in window.to_dict(orient="records")
            if _same_pair(p1, p2, row.get("winner_name"), row.get("loser_name"))
        ]
        if not matched_rows:
            continue
        matched = pd.DataFrame(matched_rows)
        matched = matched.assign(_dist=(pd.to_datetime(matched["day"]) - day).abs())
        hit = matched.sort_values("_dist").iloc[0]
        master_winner = str(hit["winner_name"])
        if _same_player(p1, master_winner):
            winner_out = p1
        elif _same_player(p2, master_winner):
            winner_out = p2
        else:
            continue
        commence = pd.to_datetime(pred.get("commence_time"), errors="coerce", utc=True)
        resolved_at = (
            commence.isoformat()
            if pd.notna(commence)
            else (day.tz_localize("UTC").isoformat() if day.tzinfo is None else day.isoformat())
        )
        rows.append(
            {
                "prediction_id": str(pred.get("prediction_id")),
                "winner": winner_out,
                "source": "master_matches_historical",
                "resolved_at": resolved_at,
            }
        )

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).drop_duplicates(subset=["prediction_id"], keep="last")


def settle_predictions_from_master(
    *,
    day_window: int = DEFAULT_DAY_WINDOW,
    dry_run: bool = False,
) -> int:
    """Resolve pending prediction_history rows from master_matches. No Odds API.

    Returns the number of newly resolved predictions (0 on dry_run, which still
    prints the would-be count via the caller).
    """
    from src.prediction_tracking import apply_prediction_winners, load_prediction_history

    history = load_prediction_history()
    if history.empty:
        _print("Prediction history empty; skipped historical prediction settle")
        return 0

    pending = history.copy()
    if "result" in pending.columns:
        pending = pending[pending["result"].fillna("pending").astype(str).str.lower().eq("pending")]
    if "sport_key" in pending.columns:
        is_wta = pending["sport_key"].astype(str).str.contains("wta", case=False, na=False)
        atp_pending = pending[~is_wta]
        wta_pending_n = int(is_wta.sum())
    else:
        atp_pending = pending
        wta_pending_n = 0

    days: list[pd.Timestamp] = []
    for _, row in atp_pending.iterrows():
        day = _bet_day(row)
        if day is not None:
            days.append(day)
    if not days:
        _print(
            f"No dated ATP pending predictions to settle historically "
            f"(pending={len(pending)}, wta_left={wta_pending_n})"
        )
        return 0

    window = pd.Timedelta(days=max(int(day_window), 0))
    min_day = (min(days) - window).normalize()
    max_day = (max(days) + window).normalize() + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
    _print(
        f"Prediction master window {min_day.date()} .. {max_day.date()} "
        f"(atp_pending={len(atp_pending)}, wta_left={wta_pending_n})"
    )
    master = _load_master_index(
        settings.master_matches_path,
        min_day=min_day,
        max_day=max_day,
    )
    _print(f"Prediction master rows in window: {len(master)}")
    resolved = resolve_predictions_from_master(history, master, day_window=day_window)
    _print(f"Predictions historically matched: {len(resolved)}")
    if resolved.empty:
        return 0
    if dry_run:
        return int(len(resolved))

    records = resolved.to_dict(orient="records")
    winners = {str(row["prediction_id"]): str(row["winner"]) for row in records}
    stamps = {
        str(row["prediction_id"]): str(row["resolved_at"])
        for row in records
        if str(row.get("resolved_at") or "").strip()
    }
    applied = apply_prediction_winners(winners, resolved_at_by_id=stamps)
    _print(f"Prediction history historically resolved: {applied}")
    return int(applied)


def expire_stale_open_bets(
    open_bets: pd.DataFrame,
    *,
    older_than_days: int = 14,
    expire_parlays: bool = True,
    covered_through: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, int]:
    """Mark unresolvable old open bets as expired (void). Returns (open_remaining, n_expired).

    When covered_through is set, a bet is kept if the master file has not moved
    at least older_than_days past that bet. Results often land in master_matches
    a few days late; voiding them on age alone drops bets the file cannot see yet.
    """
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

    if covered_through is not None and bool(expire_mask.any()):
        covered_day = pd.Timestamp(covered_through)
        if covered_day.tzinfo is not None:
            covered_day = covered_day.tz_convert(None)
        covered_day = covered_day.normalize()
        cutoff = covered_day - pd.Timedelta(days=max(int(older_than_days), 0))
        bet_days = df.apply(_bet_day, axis=1)
        still_inside_coverage_lag = bet_days.isna() | (bet_days > cutoff)
        expire_mask = expire_mask & ~still_inside_coverage_lag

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
    parser.add_argument("--day-window", type=int, default=DEFAULT_DAY_WINDOW)
    # 5 days keeps current/recent slate but clears stuck opens the API never resolved.
    parser.add_argument("--expire-days", type=int, default=5)
    parser.add_argument("--no-expire", action="store_true")
    parser.add_argument("--apply-bankroll", action="store_true", help="Also run 05_bankroll settle")
    parser.add_argument(
        "--no-predictions",
        action="store_true",
        help="Skip settling prediction_history from master_matches",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Match open bets and predictions but do not write ledgers or history",
    )
    args = parser.parse_args()

    if use_sqlite_storage():
        bootstrap_sqlite_from_csv()

    open_path = settings.open_bets_path
    settled_path = settings.settled_bets_path
    open_bets = _load_dataset(open_path, "open_bets")
    _print(f"Open bets loaded: {len(open_bets)}")

    bounds = _open_bet_day_bounds(open_bets, args.day_window)
    if bounds is None:
        master = pd.DataFrame()
        _print("No open-bet dates; skipped master match load")
    else:
        min_day, max_day = bounds
        _print(f"Master window {min_day.date()} .. {max_day.date()}")
        master = _load_master_index(
            settings.master_matches_path,
            min_day=min_day,
            max_day=max_day,
        )
    _print(f"Master match index rows: {len(master)}")

    resolved = resolve_open_bets_from_master(open_bets, master, day_window=args.day_window)
    _print(f"Historically matched: {len(resolved)}")
    newly = pd.DataFrame()
    if not resolved.empty:
        if args.dry_run:
            _print(f"Dry-run: would settle {len(resolved)} open bets")
        else:
            newly = append_settled(resolved, settled_path)
            wins = int((newly["result"] == "win").sum()) if not newly.empty else 0
            losses = int((newly["result"] == "loss").sum()) if not newly.empty else 0
            _print(f"New settled rows: {len(newly)} (wins={wins}, losses={losses})")

    if not args.no_predictions:
        pred_n = settle_predictions_from_master(day_window=args.day_window, dry_run=args.dry_run)
        if args.dry_run:
            _print(f"Dry-run: would resolve {pred_n} prediction_history rows from master_matches")

    # Apply bankroll/paper BEFORE expiring leftovers so matched opens still settle.
    if args.apply_bankroll and not args.dry_run:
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

    if args.no_expire or args.dry_run:
        return
    if master.empty or "match_date" not in master.columns:
        _print("Skipped expire; master match index is empty")
        return
    covered_through = pd.to_datetime(master["match_date"], errors="coerce").max()
    cutoff = pd.Timestamp(covered_through).normalize() - pd.Timedelta(days=args.expire_days)
    _print(
        f"Master coverage through {pd.Timestamp(covered_through).date()}; "
        f"expire unmatched bets on or before {cutoff.date()}"
    )
    open_bets = _load_dataset(open_path, "open_bets")
    remaining, n_exp = expire_stale_open_bets(
        open_bets,
        older_than_days=args.expire_days,
        covered_through=covered_through,
    )
    if n_exp:
        expired_ids = set(remaining["bet_id"].astype(str)) if "bet_id" in remaining.columns else set()
        expired = open_bets[~open_bets["bet_id"].astype(str).isin(expired_ids)]
        for _, row in expired.iterrows():
            _print(
                f"Expired {row.get('commence_time')} {row.get('bet_on')} vs {row.get('opponent')}"
            )
        _save_dataset(remaining, open_path, "open_bets")
        _print(f"Expired stale/unresolvable open bets: {n_exp} (remaining open={len(remaining)})")


if __name__ == "__main__":
    main()
