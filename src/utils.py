from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def redact_secrets(text: object) -> str:
    """Strip API keys/tokens from URLs and log-friendly exception text."""
    value = str(text or "")
    if not value:
        return value

    # Prefer a simple regex so logs stay readable (apiKey=*** not %2A%2A%2A).
    value = re.sub(
        r"([?&](?:apiKey|api_key|key|token|access_token|secret)=)[^&\s\"']+",
        r"\1***",
        value,
        flags=re.IGNORECASE,
    )
    value = re.sub(
        r"\b(ODDS_API_KEY|THE_ODDS_API_KEY|API_KEY)\s*[:=]\s*\S+",
        r"\1=***",
        value,
        flags=re.IGNORECASE,
    )
    return value


def ensure_project_dirs() -> None:
    """Ensure expected top-level directories exist."""
    for rel in ("data", "models", "src"):
        (ROOT / rel).mkdir(parents=True, exist_ok=True)


def safe_read_csv(path: Path, **kwargs: Any) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, **kwargs)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def parse_date(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce", utc=False).dt.tz_localize(None)


def normalize_surface(value: str | float | None) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "Hard"
    text = str(value).strip().lower()
    if "clay" in text:
        return "Clay"
    if "grass" in text:
        return "Grass"
    if "carpet" in text:
        return "Carpet"
    return "Hard"


# Odds API v4 events have no surface field. Map known ATP/WTA slugs; unknown
# tour keys stay Hard (indoor/hard 250s) rather than being dropped.
_CLAY_SPORT_TOKENS = (
    "french_open",
    "roland_garros",
    "italian_open",
    "madrid",
    "rome",
    "monte_carlo",
    "barcelona",
    "hamburg",
    "buenos_aires",
    "rio_open",
    "bastad",
    "umag",
    "gstaad",
    "kitzbuhel",
    "kitzbühel",
    "geneva",
    "lyon",
    "estoril",
    "bucharest",
    "munich",
    "santiago",
    "cordoba",
    "houston",
    "marrakech",
    "casablanca",
)
_GRASS_SPORT_TOKENS = (
    "wimbledon",
    "queens",
    "queen_s",
    "halle",
    "stuttgart",
    "hertogenbosch",
    "s_hertogenbosch",
    "eastbourne",
    "mallorca",
    "newport",
    "s-hertogenbosch",
)


def surface_from_sport_key(sport_key: str | None, fallback: str = "Hard") -> str:
    """Best-effort surface from an Odds API sport_key (e.g. tennis_atp_french_open)."""
    key = str(sport_key or "").strip().lower()
    if not key:
        return normalize_surface(fallback)
    if any(tok in key for tok in _CLAY_SPORT_TOKENS):
        return "Clay"
    if any(tok in key for tok in _GRASS_SPORT_TOKENS):
        return "Grass"
    return normalize_surface(fallback)


_EXCLUDED_SPORT_TOKENS = (
    "doubles",
    "winner",
    "outright",
    "exhibition",
    "legends",
    "hopman",
    "intrasquad",
    "demo",
)

ATP_TOUR_LEVELS = {"G", "M", "A", "F", "D", "O"}
_ATP_TOUR_SERIES_TOKENS = (
    "grand slam",
    "masters",
    "atp250",
    "atp 250",
    "atp500",
    "atp 500",
    "atp finals",
    "tour finals",
    "masters cup",
    "olympic",
    "davis",
    "united cup",
    "next gen",
)
_SURNAME_PARTICLES = {
    "del",
    "de",
    "van",
    "von",
    "di",
    "da",
    "le",
    "la",
    "dos",
    "das",
    "st",
    "saint",
    "mc",
    "mac",
}


def is_atp_singles_sport_key(sport_key: str | None) -> bool:
    """True for ATP singles h2h keys. WTA, doubles, and outrights fail closed."""
    key = str(sport_key or "").strip().lower()
    if not key.startswith("tennis_atp"):
        return False
    return not any(tok in key for tok in _EXCLUDED_SPORT_TOKENS)


def is_atp_tour_level(value: object) -> bool:
    """Sackmann G/M/A/F/D/O or Kaggle Series strings. Challenger/Futures are False."""
    text = str(value or "").strip()
    if not text or text.lower() in {"nan", "none"}:
        return False
    upper = text.upper()
    if upper in ATP_TOUR_LEVELS:
        return True
    if upper in {"C", "S"}:
        return False
    lower = text.lower()
    if "challenger" in lower or "future" in lower or lower == "itf":
        return False
    return any(tok in lower for tok in _ATP_TOUR_SERIES_TOKENS)


def is_futures_level(value: object) -> bool:
    text = str(value or "").strip()
    if not text or text.lower() in {"nan", "none"}:
        return False
    upper = text.upper()
    if upper == "S":
        return True
    lower = text.lower()
    return "future" in lower or lower == "itf" or "itf " in lower


def week_monday(date: object) -> str:
    """Monday of the tournament week (Sackmann tourney_date convention)."""
    dt = pd.to_datetime(date, errors="coerce")
    if pd.isna(dt):
        return ""
    monday = dt.normalize() - pd.Timedelta(days=int(dt.weekday()))
    return monday.strftime("%Y-%m-%d")


def _name_parts_for_join(value: str | float | None) -> list[str]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return []
    text = str(value).strip().lower()
    text = re.sub(r"\s+", " ", text)
    text = text.replace(".", "")
    text = text.replace("-", "_")
    text = re.sub(r"[^a-z_\s]", "", text)
    return [p for p in text.split() if p]


def player_join_keys(value: str | float | None) -> list[str]:
    """Candidate Last-F keys. Full names emit last-token and last-two-token surnames."""
    parts = _name_parts_for_join(value)
    if not parts:
        return []
    keys: list[str] = []

    def _add(key: str) -> None:
        key = key.strip()
        if key and key not in keys:
            keys.append(key)

    if len(parts) == 1:
        _add(parts[0])
        return keys

    last = parts[-1]
    if len(last) <= 2:
        _add(f"{' '.join(parts[:-1])} {last[0]}")
        return keys

    i = len(parts) - 1
    while i > 1 and parts[i - 1] in _SURNAME_PARTICLES:
        i -= 1
    _add(f"{' '.join(parts[i:])} {parts[0][0]}")
    if len(parts) >= 3:
        _add(f"{parts[-2]} {parts[-1]} {parts[0][0]}")
    return keys


def player_join_key(value: str | float | None) -> str:
    """Unify 'Carlos Alcaraz' and 'Alcaraz C.' / 'Alcaraz C.M.' to 'alcaraz c'."""
    keys = player_join_keys(value)
    return keys[0] if keys else ""


def identity_match_key(date: object, player_a: object, player_b: object) -> str:
    """Week-level join key that matches Sackmann full names to Last F. odds names."""
    week = week_monday(date)
    p1, p2 = sorted([player_join_key(player_a), player_join_key(player_b)])
    return f"{week}|{p1}|{p2}"


def identity_match_keys(date: object, player_a: object, player_b: object) -> list[str]:
    """Primary week key plus previous Monday (Slam week 2) and surname variants."""
    weeks = [week_monday(date)]
    dt = pd.to_datetime(date, errors="coerce")
    if pd.notna(dt):
        prev = dt.normalize() - pd.Timedelta(days=int(dt.weekday()) + 7)
        prev_s = prev.strftime("%Y-%m-%d")
        if prev_s not in weeks:
            weeks.append(prev_s)
    keys: list[str] = []
    for week in weeks:
        if not week:
            continue
        for pa in player_join_keys(player_a):
            for pb in player_join_keys(player_b):
                p1, p2 = sorted([pa, pb])
                key = f"{week}|{p1}|{p2}"
                if key not in keys:
                    keys.append(key)
    return keys


def clean_player_name(value: str | float | None) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    text = str(value).strip().lower()
    text = re.sub(r"\s+", " ", text)
    text = text.replace(".", "")
    text = text.replace("-", " ")
    text = re.sub(r"[^a-z\s]", "", text)
    return text.strip()


def match_key(date: pd.Timestamp | str, player_a: str, player_b: str) -> str:
    dt = pd.to_datetime(date, errors="coerce")
    day = ""
    if pd.notna(dt):
        day = dt.strftime("%Y-%m-%d")
    p1, p2 = sorted([clean_player_name(player_a), clean_player_name(player_b)])
    return f"{day}|{p1}|{p2}"


def decimal_to_prob(odds: float | int | None) -> float:
    try:
        odds_value = float(odds)
    except (TypeError, ValueError):
        return float("nan")
    if odds_value <= 1:
        return float("nan")
    return 1.0 / odds_value


def remove_vig_two_way(odds_a: float | int | None, odds_b: float | int | None) -> tuple[float, float]:
    p_a_raw = decimal_to_prob(odds_a)
    p_b_raw = decimal_to_prob(odds_b)
    if np.isnan(p_a_raw) or np.isnan(p_b_raw):
        return float("nan"), float("nan")
    total = p_a_raw + p_b_raw
    if total <= 0:
        return float("nan"), float("nan")
    return p_a_raw / total, p_b_raw / total


def calculate_kelly_stake(
    bankroll: float,
    win_prob: float,
    decimal_odds: float,
    fraction: float = 0.25,
    min_stake: float = 5.0,
    max_stake: float = 100.0,
) -> float:
    """
    Fractional Kelly stake for decimal odds.
    Formula: f* = (b*p - q) / b, where b = odds - 1.
    """
    if bankroll <= 0:
        return 0.0
    if decimal_odds <= 1:
        return 0.0
    p = max(0.0, min(1.0, win_prob))
    q = 1.0 - p
    b = decimal_odds - 1.0
    edge_fraction = ((b * p) - q) / b
    edge_fraction = max(0.0, edge_fraction)
    stake = bankroll * edge_fraction * fraction
    if stake <= 0:
        return 0.0
    return float(max(min_stake, min(max_stake, round(stake, 2))))


def _load_bankroll_frame(path: Path) -> pd.DataFrame:
    from config import settings

    if settings.storage_backend == "sqlite":
        try:
            from src.storage import TABLE_MAP, read_frame

            frame = read_frame(TABLE_MAP["bankroll"])
            if not frame.empty:
                return frame
        except Exception:
            # Fall back to CSV snapshot if sqlite is unavailable during startup/migration.
            pass

    return safe_read_csv(path)


def get_current_bankroll(path: Path, fallback: float = 100.0) -> float:
    df = _load_bankroll_frame(path)
    if df.empty or "balance" not in df.columns:
        return float(fallback)
    last = pd.to_numeric(df["balance"], errors="coerce").dropna()
    if last.empty:
        return float(fallback)
    return float(last.iloc[-1])


def init_bankroll_if_missing(path: Path, starting_balance: float) -> None:
    if path.exists():
        return
    seed = pd.DataFrame(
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
                "notes": "auto-init",
            }
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    seed.to_csv(path, index=False)


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)
