from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from config import settings
from src.storage import TABLE_MAP, export_csv, read_frame, use_sqlite_storage, write_frame
from src.utils import clean_player_name


PREDICTION_COLUMNS = [
    "prediction_id",
    "generated_at",
    "prediction_date",
    "event_id",
    "sport_key",
    "commence_time",
    "surface",
    "p1",
    "p2",
    "p1_prob",
    "p2_prob",
    "predicted_side",
    "predicted_winner",
    "predicted_prob",
    "p1_best_odds",
    "p2_best_odds",
    "result",
    "winner",
    "predicted_correct",
    "resolved_at",
]


def _load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=PREDICTION_COLUMNS)
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=PREDICTION_COLUMNS)


def load_prediction_history(path: Path = settings.prediction_history_path) -> pd.DataFrame:
    if use_sqlite_storage():
        df = read_frame(TABLE_MAP["prediction_history"])
        if not df.empty:
            return df
    return _load_csv(path)


def save_prediction_history(df: pd.DataFrame, path: Path = settings.prediction_history_path) -> None:
    out = df.copy()
    for col in PREDICTION_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan
    out = out.reindex(columns=PREDICTION_COLUMNS)

    if use_sqlite_storage():
        write_frame(TABLE_MAP["prediction_history"], out)
    export_csv(path, out)


def _prediction_id(row: pd.Series, generated_day: str) -> str:
    event_id = str(row.get("event_id", "")).strip()
    if event_id and event_id.lower() != "nan":
        return f"{generated_day}-{event_id}"

    commence = pd.to_datetime(row.get("commence_time"), errors="coerce", utc=True)
    commence_key = commence.strftime("%Y%m%d%H%M") if pd.notna(commence) else "no-time"
    p1 = clean_player_name(str(row.get("p1", ""))).replace(" ", "-") or "p1"
    p2 = clean_player_name(str(row.get("p2", ""))).replace(" ", "-") or "p2"
    return f"{generated_day}-{commence_key}-{p1}-{p2}"


def append_prediction_history(
    scored_df: pd.DataFrame,
    path: Path = settings.prediction_history_path,
    generated_at: pd.Timestamp | None = None,
) -> int:
    if scored_df.empty:
        return 0

    now = generated_at or pd.Timestamp.now("UTC")
    generated_day = now.strftime("%Y%m%d")
    rows: list[dict[str, object]] = []

    for _, row in scored_df.iterrows():
        p1_prob = pd.to_numeric(row.get("p1_win_prob"), errors="coerce")
        if pd.isna(p1_prob):
            continue

        p1_prob = float(p1_prob)
        p2_prob = 1.0 - p1_prob
        if p1_prob >= p2_prob:
            predicted_side = "p1"
            predicted_winner = row.get("p1", "")
            predicted_prob = p1_prob
        else:
            predicted_side = "p2"
            predicted_winner = row.get("p2", "")
            predicted_prob = p2_prob

        commence = pd.to_datetime(row.get("commence_time"), errors="coerce", utc=True)
        rows.append(
            {
                "prediction_id": _prediction_id(row, generated_day),
                "generated_at": now.isoformat(),
                "prediction_date": now.strftime("%Y-%m-%d"),
                "event_id": row.get("event_id"),
                "sport_key": row.get("sport_key"),
                "commence_time": commence.isoformat() if pd.notna(commence) else "",
                "surface": row.get("surface"),
                "p1": row.get("p1"),
                "p2": row.get("p2"),
                "p1_prob": round(p1_prob, 6),
                "p2_prob": round(p2_prob, 6),
                "predicted_side": predicted_side,
                "predicted_winner": predicted_winner,
                "predicted_prob": round(predicted_prob, 6),
                "p1_best_odds": row.get("p1_best_odds"),
                "p2_best_odds": row.get("p2_best_odds"),
                "result": "pending",
                "winner": "",
                "predicted_correct": np.nan,
                "resolved_at": "",
            }
        )

    if not rows:
        return 0

    existing = load_prediction_history(path)
    incoming = pd.DataFrame(rows, columns=PREDICTION_COLUMNS)
    if existing.empty or "prediction_id" not in existing.columns:
        merged = incoming
        added = len(incoming)
    else:
        existing = existing.copy()
        existing["prediction_id"] = existing["prediction_id"].astype(str)
        incoming["prediction_id"] = incoming["prediction_id"].astype(str)
        new_rows = incoming[~incoming["prediction_id"].isin(existing["prediction_id"])].copy()
        if new_rows.empty:
            return 0
        merged = pd.concat([existing, new_rows], ignore_index=True)
        added = len(new_rows)

    save_prediction_history(merged, path)
    return int(added)


def _pending_predictions(history: pd.DataFrame) -> pd.DataFrame:
    if history.empty:
        return history.copy()
    pending = history.copy()
    if "result" in pending.columns:
        pending = pending[pending["result"].fillna("pending").astype(str).str.lower().eq("pending")]
    return pending


def pending_prediction_sport_keys(
    path: Path = settings.prediction_history_path,
    *,
    max_age_days: int | None = None,
    now: datetime | None = None,
) -> set[str]:
    """Sport keys for pending scored events.

    When max_age_days is set, only rows whose commence_time is within that many
    days of now are included. Unparseable commence_time is dropped in that mode
    so stale/unknown events cannot trigger Odds API score pulls.
    """
    history = load_prediction_history(path)
    if history.empty or "sport_key" not in history.columns:
        return set()

    pending = _pending_predictions(history)
    if "event_id" in pending.columns:
        pending = pending[pending["event_id"].astype(str).str.strip().ne("")]

    if max_age_days is not None:
        commence = pd.to_datetime(pending.get("commence_time"), errors="coerce", utc=True)
        now_utc = now or datetime.now(timezone.utc)
        if now_utc.tzinfo is None:
            now_utc = now_utc.replace(tzinfo=timezone.utc)
        cutoff = pd.Timestamp(now_utc) - pd.Timedelta(days=max(0, int(max_age_days)))
        pending = pending.loc[commence.notna() & (commence >= cutoff)]

    return set(
        pending["sport_key"].dropna().astype(str).str.strip().replace("", np.nan).dropna().tolist()
    )


def settle_prediction_history(
    event_map: dict[str, tuple[bool, str | None]],
    path: Path = settings.prediction_history_path,
) -> int:
    history = load_prediction_history(path)
    if history.empty or "event_id" not in history.columns:
        return 0

    updated = history.copy()
    for col in PREDICTION_COLUMNS:
        if col not in updated.columns:
            updated[col] = np.nan
    for col in ("result", "winner", "predicted_correct", "resolved_at"):
        updated[col] = updated[col].astype("object")

    if "result" in updated.columns:
        pending_mask = updated["result"].fillna("pending").astype(str).str.lower().eq("pending")
    else:
        pending_mask = pd.Series(True, index=updated.index)

    resolved_count = 0
    resolved_at = pd.Timestamp.now("UTC").isoformat()

    for idx, row in updated[pending_mask].iterrows():
        event_id = str(row.get("event_id", "")).strip()
        if not event_id:
            continue

        rec = event_map.get(event_id)
        if not rec:
            continue

        completed, winner = rec
        if not completed or not winner:
            continue

        correct = clean_player_name(winner) == clean_player_name(str(row.get("predicted_winner", "")))
        updated.at[idx, "result"] = "correct" if correct else "incorrect"
        updated.at[idx, "winner"] = winner
        updated.at[idx, "predicted_correct"] = bool(correct)
        updated.at[idx, "resolved_at"] = resolved_at
        resolved_count += 1

    if resolved_count:
        save_prediction_history(updated, path)

    return resolved_count


def apply_prediction_winners(
    winners_by_id: dict[str, str],
    path: Path = settings.prediction_history_path,
    *,
    resolved_at_by_id: dict[str, str] | None = None,
) -> int:
    """Resolve pending prediction_id rows from a winner map. No Odds API."""
    if not winners_by_id:
        return 0

    history = load_prediction_history(path)
    if history.empty or "prediction_id" not in history.columns:
        return 0

    updated, resolved_count = apply_winners_to_history(
        history, winners_by_id, resolved_at_by_id=resolved_at_by_id
    )
    if resolved_count:
        save_prediction_history(updated, path)
    return resolved_count


def apply_winners_to_history(
    history: pd.DataFrame,
    winners_by_id: dict[str, str],
    *,
    resolved_at: str | None = None,
    resolved_at_by_id: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, int]:
    """Pure apply of winner names onto pending prediction rows."""
    if history.empty or not winners_by_id:
        return history.copy() if not history.empty else history, 0

    updated = history.copy()
    for col in PREDICTION_COLUMNS:
        if col not in updated.columns:
            updated[col] = np.nan
    for col in ("result", "winner", "predicted_correct", "resolved_at"):
        updated[col] = updated[col].astype("object")

    pending_mask = updated["result"].fillna("pending").astype(str).str.lower().eq("pending")
    default_stamp = resolved_at or pd.Timestamp.now("UTC").isoformat()
    stamps = resolved_at_by_id or {}
    resolved_count = 0

    for idx, row in updated[pending_mask].iterrows():
        pid = str(row.get("prediction_id", "")).strip()
        if not pid:
            continue
        winner = str(winners_by_id.get(pid, "") or "").strip()
        if not winner:
            continue
        correct = clean_player_name(winner) == clean_player_name(str(row.get("predicted_winner", "")))
        stamp = str(stamps.get(pid) or "").strip() or default_stamp
        updated.at[idx, "result"] = "correct" if correct else "incorrect"
        updated.at[idx, "winner"] = winner
        updated.at[idx, "predicted_correct"] = bool(correct)
        updated.at[idx, "resolved_at"] = stamp
        resolved_count += 1

    return updated, resolved_count


def _period_bounds(period: str, now: datetime) -> tuple[datetime, str]:
    if period == "weekly":
        return now - timedelta(days=7), "last 7 days"
    if period == "monthly":
        return now - timedelta(days=30), "last 30 days"
    raise ValueError("period must be weekly or monthly")


def format_prediction_feedback(
    period: str,
    path: Path = settings.prediction_history_path,
    now: datetime | None = None,
) -> str | None:
    history = load_prediction_history(path)
    if history.empty:
        return None

    now_utc = now or datetime.now(timezone.utc)
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)
    since, label = _period_bounds(period, now_utc)

    data = history.copy()
    data["resolved_at_dt"] = pd.to_datetime(data.get("resolved_at"), errors="coerce", utc=True)
    data = data.dropna(subset=["resolved_at_dt"])
    data = data[(data["resolved_at_dt"] >= since) & (data["resolved_at_dt"] <= now_utc)]
    data = data[data.get("result", pd.Series(dtype=str)).astype(str).str.lower().isin(["correct", "incorrect"])]
    if data.empty:
        return None

    correct = int((data["result"].astype(str).str.lower() == "correct").sum())
    total = int(len(data))
    accuracy = (correct / total) * 100.0 if total else 0.0
    incorrect = total - correct

    by_surface = ""
    if "surface" in data.columns:
        surface_rows: list[str] = []
        for surface, group in data.groupby(data["surface"].fillna("Unknown").astype(str)):
            decisions = int(len(group))
            if decisions < 2:
                continue
            wins = int((group["result"].astype(str).str.lower() == "correct").sum())
            surface_rows.append(f"{surface}: {(wins / decisions) * 100.0:.1f}% ({wins}/{decisions})")
        if surface_rows:
            by_surface = "\nBy surface: " + "; ".join(surface_rows[:4])

    title = "Weekly" if period == "weekly" else "Monthly"
    return (
        f"{title} prediction feedback ({label})\n"
        f"Accuracy: {accuracy:.1f}% ({correct}/{total})\n"
        f"Incorrect: {incorrect}"
        f"{by_surface}"
    )
