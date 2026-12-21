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
from src.prediction_tracking import pending_prediction_sport_keys, settle_prediction_history
from src.storage import TABLE_MAP, bootstrap_sqlite_from_csv, export_csv, read_frame, use_sqlite_storage, write_frame
from src.utils import clean_player_name


def _print(msg: str) -> None:
    print(f"[07_auto_settle] {msg}")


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


def _safe_error_message(exc: Exception) -> str:
    text = str(exc)
    return re.sub(r"(apiKey=)[^&\s]+", r"\1***", text, flags=re.IGNORECASE)


def _to_score(value: object) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    m = re.search(r"-?\d+(?:\.\d+)?", text)
    if not m:
        return None
    try:
        return float(m.group(0))
    except Exception:  # noqa: BLE001
        return None


def _winner_from_event(event: dict[str, object]) -> str | None:
    for key in ("winner", "winning_team", "winner_name"):
        v = event.get(key)
        if v:
            return str(v)

    scores = event.get("scores")
    if isinstance(scores, list) and scores:
        scored_rows: list[tuple[str, float]] = []
        for row in scores:
            if not isinstance(row, dict):
                continue
            name = str(row.get("name", "")).strip()
            score = _to_score(row.get("score"))
            if name and score is not None:
                scored_rows.append((name, score))

        if len(scored_rows) >= 2:
            sets_won = [score for _, score in scored_rows[:2]]
            # Completed BO3/BO5 requires 2 (or 3) sets. A 1-0 score on a
            # completed event is a walkover or set-1 retirement — void it
            # rather than grading the retiring player as the winner.
            if max(sets_won) < 2:
                return None
            scored_rows.sort(key=lambda x: x[1], reverse=True)
            if scored_rows[0][1] == scored_rows[1][1]:
                return None
            return scored_rows[0][0]

    home = str(event.get("home_team", "")).strip()
    away = str(event.get("away_team", "")).strip()
    home_score = _to_score(event.get("home_score"))
    away_score = _to_score(event.get("away_score"))
    if home and away and home_score is not None and away_score is not None and home_score != away_score:
        return home if home_score > away_score else away

    return None


def _fetch_scores_for_sport(
    sport_key: str,
    days_from: int,
    client: "OddsApiClient | None" = None,
) -> list[dict[str, object]]:
    if not settings.odds_api_key:
        raise RuntimeError("ODDS_API_KEY missing in .env")

    from src.odds_api_client import OddsApiClient

    api = client or OddsApiClient()
    response = api.get(
        f"sports/{sport_key}/scores",
        {
            # The Odds API scores endpoint rejects daysFrom > 3 (HTTP 422).
            "daysFrom": max(1, min(int(days_from), 3)),
            "dateFormat": "iso",
        },
        purpose="settle",
    )
    if response.skipped:
        raise RuntimeError(response.error or response.skipped)
    if response.status_code == 404:
        _print(f"Scores endpoint unavailable for sport key: {sport_key}")
        return []
    if not response.ok:
        raise RuntimeError(response.error or f"HTTP {response.status_code}")

    payload = response.payload
    return payload if isinstance(payload, list) else []


def _build_event_map(sport_keys: set[str], days_from: int) -> dict[str, tuple[bool, str | None]]:
    from src.odds_api_client import OddsApiClient, describe_budget

    event_map: dict[str, tuple[bool, str | None]] = {}
    client = OddsApiClient()
    _print(f"Odds budget before settle: {describe_budget(client)}")
    for sport_key in sorted(sport_keys):
        if not sport_key or sport_key == "multi":
            continue
        if not client.can_request(purpose="settle", need=1):
            _print(
                f"Stopping score pulls early — settle budget exhausted ({describe_budget(client)})"
            )
            break
        try:
            events = _fetch_scores_for_sport(sport_key, days_from=days_from, client=client)
        except Exception as exc:  # noqa: BLE001
            _print(f"Could not fetch scores for {sport_key}: {_safe_error_message(exc)}")
            continue

        for event in events:
            if not isinstance(event, dict):
                continue
            event_id = str(event.get("id", "")).strip()
            if not event_id:
                continue
            completed = bool(event.get("completed", False))
            winner = _winner_from_event(event)
            event_map[event_id] = (completed, winner)

    return event_map


def auto_build_settled(
    open_bets_path: Path,
    days_from: int = settings.settle_days_from,
    event_map: dict[str, tuple[bool, str | None]] | None = None,
) -> pd.DataFrame:
    open_bets = _load_dataset(open_bets_path, "open_bets")
    if open_bets.empty:
        _print("No open bets found")
        return pd.DataFrame()

    active = open_bets.copy()
    if "status" in active.columns:
        active = active[active["status"].astype(str).str.lower().eq("open")]

    active = active[active.get("event_id", pd.Series(dtype=str)).astype(str).ne("PARLAY")]
    active = active.dropna(subset=["event_id", "sport_key", "bet_id", "bet_on"])
    if active.empty:
        _print("No settle-eligible open bets found (non-parlay)")
        return pd.DataFrame()

    if event_map is None:
        sport_keys = set(active["sport_key"].astype(str).unique())
        event_map = _build_event_map(sport_keys, days_from=days_from)

    if not event_map:
        _print("No scored events returned from API")
        return pd.DataFrame()

    rows: list[dict[str, object]] = []
    for _, bet in active.iterrows():
        event_id = str(bet.get("event_id", "")).strip()
        rec = event_map.get(event_id)
        if not rec:
            continue

        completed, winner = rec
        if not completed:
            continue

        bet_on = str(bet.get("bet_on", ""))
        stake = float(pd.to_numeric(bet.get("stake"), errors="coerce") or 0.0)
        odds = float(pd.to_numeric(bet.get("odds"), errors="coerce") or 0.0)
        if not winner:
            result = "void"
            payout = round(stake, 2)
            winner_name = ""
        else:
            won = clean_player_name(winner) == clean_player_name(bet_on)
            result = "win" if won else "loss"
            payout = round(stake * odds, 2) if won and odds > 1 else 0.0
            winner_name = winner

        rows.append(
            {
                "bet_id": str(bet.get("bet_id")),
                "event_id": event_id,
                "sport_key": str(bet.get("sport_key")),
                "bet_date": str(bet.get("bet_date", "")),
                "commence_time": str(bet.get("commence_time", "")),
                "winner": winner_name,
                "result": result,
                "payout": payout,
                "resolved_at": pd.Timestamp.now("UTC").isoformat(),
                "source": "odds_api_scores",
            }
        )

    if not rows:
        _print("No completed open bets could be resolved yet")
        return pd.DataFrame()

    return pd.DataFrame(rows).drop_duplicates(subset=["bet_id"], keep="last")


def append_settled(resolved: pd.DataFrame, settled_path: Path) -> pd.DataFrame:
    existing = _load_dataset(settled_path, "settled_bets")
    if existing.empty:
        merged = resolved.copy()
        newly_added = resolved.copy()
    else:
        existing = existing.copy()
        existing["bet_id"] = existing["bet_id"].astype(str)
        resolved = resolved.copy()
        resolved["bet_id"] = resolved["bet_id"].astype(str)
        newly_added = resolved[~resolved["bet_id"].isin(existing["bet_id"])].copy()
        if newly_added.empty:
            return pd.DataFrame()
        merged = pd.concat([existing, newly_added], ignore_index=True)

    _save_dataset(merged, settled_path, "settled_bets")
    return newly_added


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-resolve open bets from The Odds API scores endpoint")
    parser.add_argument("--days-from", type=int, default=settings.settle_days_from, help="How many days of scores history to query")
    parser.add_argument("--open-bets", type=str, default=str(settings.open_bets_path))
    parser.add_argument("--settled", type=str, default=str(settings.settled_bets_path))
    args = parser.parse_args()

    if use_sqlite_storage():
        bootstrap_sqlite_from_csv()
        _print(f"Storage backend: sqlite -> {settings.sqlite_path}")

    open_bets_path = Path(args.open_bets)
    settled_path = Path(args.settled)

    open_bets = _load_dataset(open_bets_path, "open_bets")
    sport_keys: set[str] = set()
    if not open_bets.empty and "sport_key" in open_bets.columns:
        active = open_bets.copy()
        if "status" in active.columns:
            active = active[active["status"].astype(str).str.lower().eq("open")]
        if "event_id" in active.columns:
            active = active[active["event_id"].astype(str).ne("PARLAY")]
        sport_keys.update(active.get("sport_key", pd.Series(dtype=str)).dropna().astype(str).tolist())
    # Prefer open-bet sports. Only spend leftover settle quota on *recent*
    # prediction history. Odds API scores only cover ~3 days, so stale pending
    # keys (French Open, etc.) must not trigger score pulls.
    api_days = max(1, min(int(args.days_from), 3))
    recent_pending_keys = pending_prediction_sport_keys(max_age_days=api_days)
    if sport_keys:
        _print(f"Settle sport keys from open bets: {sorted(sport_keys)}")
    elif recent_pending_keys:
        max_pulls = max(1, int(getattr(settings, "odds_max_sport_pulls_per_run", 2)))
        capped = sorted(recent_pending_keys)[:max_pulls]
        sport_keys.update(capped)
        _print(f"No open bets; settling recent prediction history for: {capped}")
    else:
        stale_keys = pending_prediction_sport_keys()
        if stale_keys:
            _print(
                f"Skipping prediction score pulls: {len(stale_keys)} pending sport key(s) "
                f"are older than daysFrom={api_days} ({sorted(stale_keys)[:8]})"
            )

    event_map = _build_event_map(sport_keys, days_from=args.days_from) if sport_keys else {}
    prediction_resolved = settle_prediction_history(event_map)
    if prediction_resolved:
        _print(f"Prediction history resolved: {prediction_resolved} -> {settings.prediction_history_path}")

    resolved = auto_build_settled(open_bets_path, days_from=args.days_from, event_map=event_map)

    # Odds API only covers ~3 days; fill older singles from master_matches.
    # Bound the master CSV load to open-bet dates so a 200MB file cannot OOM the host.
    try:
        from src.settle_historical import (
            DEFAULT_DAY_WINDOW,
            _bet_day,
            _load_master_index,
            resolve_open_bets_from_master,
        )

        open_now = _load_dataset(open_bets_path, "open_bets")
        active_now = open_now
        if not active_now.empty and "status" in active_now.columns:
            active_now = active_now[active_now["status"].astype(str).str.lower().eq("open")]
        if not active_now.empty and "event_id" in active_now.columns:
            active_now = active_now[active_now["event_id"].astype(str).ne("PARLAY")]

        day_window = DEFAULT_DAY_WINDOW
        bet_days = []
        if not active_now.empty:
            for _, row in active_now.iterrows():
                d = _bet_day(row)
                if d is not None:
                    bet_days.append(d)

        if not bet_days:
            _print("Historical settle skipped: no open singles with parseable dates")
        else:
            min_day = min(bet_days) - pd.Timedelta(days=day_window + 1)
            max_day = max(bet_days) + pd.Timedelta(days=day_window + 1)
            _print(
                f"Historical master load window: {min_day.date()} .. {max_day.date()} "
                f"({len(bet_days)} open singles)"
            )
            master = _load_master_index(
                settings.master_matches_path,
                min_day=min_day,
                max_day=max_day,
            )
            _print(f"Historical master rows in window: {len(master)}")
            hist = resolve_open_bets_from_master(open_now, master, day_window=day_window)
            if not hist.empty:
                _print(f"Historical master matches resolved candidates: {len(hist)}")
                if resolved.empty:
                    resolved = hist
                else:
                    resolved = (
                        pd.concat([resolved, hist], ignore_index=True)
                        .drop_duplicates(subset=["bet_id"], keep="first")
                    )
    except Exception as exc:  # noqa: BLE001
        _print(f"Historical settle skipped: {_safe_error_message(exc)}")

    try:
        from src.settle_historical import DEFAULT_DAY_WINDOW, settle_predictions_from_master

        hist_pred = settle_predictions_from_master(day_window=DEFAULT_DAY_WINDOW)
        if hist_pred:
            _print(
                f"Prediction history historically resolved: {hist_pred} -> {settings.prediction_history_path}"
            )
    except Exception as exc:  # noqa: BLE001
        _print(f"Historical prediction settle skipped: {_safe_error_message(exc)}")

    if resolved.empty:
        return

    newly_added = append_settled(resolved, settled_path)
    if newly_added.empty:
        _print("Resolved bets were already present in settled_bets")
        return

    wins = int((newly_added["result"] == "win").sum())
    losses = int((newly_added["result"] == "loss").sum())
    _print(f"Appended settled rows: {len(newly_added)} (wins={wins}, losses={losses}) -> {settled_path}")


if __name__ == "__main__":
    main()
