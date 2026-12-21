from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from config import settings
from src.prediction_tracking import append_prediction_history
from src.utils import (
    calculate_kelly_stake,
    clean_player_name,
    get_current_bankroll,
    is_atp_singles_sport_key,
    normalize_surface,
    remove_vig_two_way,
    surface_from_sport_key,
)


DEFAULT_STATE = {
    "rank": 200.0,
    "age": 27.0,
    "height": 185.0,
    "hand": "R",
    "pre_surface_elo": 1500.0,
    "pre_overall_elo": 1500.0,
    "pre_blended_elo": 1500.0,
    "rolling_win_rate_20": 0.50,
    "rolling_serve_win_20": 0.60,
    "rolling_return_win_20": 0.38,
    "rolling_bp_save_20": 0.60,
    "rolling_bp_conv_20": 0.35,
    "days_since_last_match": 14.0,
    "match_date": pd.NaT,
}

BET_OUTPUT_COLUMNS = [
    "bet_id",
    "generated_at",
    "event_id",
    "sport_key",
    "commence_time",
    "surface",
    "match",
    "bet_on",
    "opponent",
    "our_prob",
    "bookie_implied",
    "edge_pct",
    "odds",
    "stake",
    "type",
    "p1_prob",
    "p2_prob",
]

def _print(msg: str) -> None:
    print(f"[04_predict_value] {msg}")


def load_artifact(path: Path) -> dict[str, object]:
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found: {path}. Run src/03_train.py first.")
    artifact = joblib.load(path)
    if "model" not in artifact or "feature_columns" not in artifact:
        raise ValueError("Invalid model artifact format")
    return artifact


UPCOMING_COLUMNS = [
    "event_id",
    "sport_key",
    "commence_time",
    "surface",
    "p1",
    "p2",
    "p1_best_odds",
    "p2_best_odds",
    "p1_best_bookie",
    "p2_best_bookie",
    "p1_implied_fair",
    "p2_implied_fair",
    "favorite",
    "best_odds",
    "bookie_implied",
]


def load_upcoming(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Upcoming file not found: {path}. Run src/01_data_pull.py first.")
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        # Quota skips / failed pulls may leave a 0-byte file. Treat as no slate.
        _print(f"Upcoming file is empty ({path}); nothing to score")
        return pd.DataFrame(columns=UPCOMING_COLUMNS)
    if df.empty:
        return pd.DataFrame(columns=list(df.columns) or UPCOMING_COLUMNS)
    required = {"p1", "p2", "p1_best_odds", "p2_best_odds"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"upcoming.csv missing required columns: {sorted(missing)}")

    if "surface" not in df.columns:
        df["surface"] = "Hard"
    if "commence_time" not in df.columns:
        df["commence_time"] = pd.Timestamp.now("UTC")

    raw_surface = df["surface"].map(normalize_surface)
    if "sport_key" in df.columns:
        mapped = df["sport_key"].map(lambda k: surface_from_sport_key(k, fallback="Hard"))
        df["surface"] = np.where(mapped.ne("Hard"), mapped, raw_surface)
    else:
        df["surface"] = raw_surface
    df["commence_time"] = pd.to_datetime(df["commence_time"], errors="coerce")
    df["p1_best_odds"] = pd.to_numeric(df["p1_best_odds"], errors="coerce")
    df["p2_best_odds"] = pd.to_numeric(df["p2_best_odds"], errors="coerce")
    df = df.dropna(subset=["p1", "p2", "p1_best_odds", "p2_best_odds"]).copy()
    df = df[df["p1_best_odds"] > 1].copy()
    df = df[df["p2_best_odds"] > 1].copy()
    if "sport_key" in df.columns:
        before = len(df)
        df = df[df["sport_key"].map(is_atp_singles_sport_key)].copy()
        dropped = before - len(df)
        if dropped:
            _print(f"Dropped {dropped} non-ATP-singles upcoming rows")
    return df.reset_index(drop=True)


def load_surface_elo(path: Path) -> dict:
    import pickle

    if not path.exists():
        return {}
    try:
        with path.open("rb") as handle:
            payload = pickle.load(handle)
    except Exception:  # noqa: BLE001
        return {}
    return payload if isinstance(payload, dict) else {}


def overlay_post_match_elo(
    state: dict[str, object],
    elo_payload: dict,
    surface: str,
) -> dict[str, object]:
    """Prefer post-match pickle Elo over the pre-match tail in player_surface_state."""
    if not elo_payload:
        return state
    player = str(state.get("player_clean") or "")
    if not player:
        return state
    overall = elo_payload.get("_overall") or {}
    surf_map = elo_payload.get(surface) or {}
    if player in surf_map:
        state["pre_surface_elo"] = float(surf_map[player])
    if player in overall:
        state["pre_overall_elo"] = float(overall[player])
    try:
        state["pre_blended_elo"] = 0.5 * float(state["pre_surface_elo"]) + 0.5 * float(
            state["pre_overall_elo"]
        )
    except (TypeError, ValueError):
        pass
    return state


def load_player_state(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Player state missing: {path}. Run src/02_features.py first.")
    df = pd.read_csv(path)
    if "player_clean" not in df.columns:
        df["player_clean"] = df["player"].map(clean_player_name)
    df["surface"] = df["surface"].map(normalize_surface)
    df.loc[df["surface"] == "Any", "surface"] = "ANY"
    df["match_date"] = pd.to_datetime(df["match_date"], errors="coerce")
    return df


def build_h2h_lookup(master_path: Path) -> dict[tuple[str, str], dict[str, int]]:
    if not master_path.exists():
        return {}
    master = pd.read_csv(master_path, low_memory=False)
    required = {"winner_name", "loser_name"}
    if not required.issubset(set(master.columns)):
        return {}

    store: dict[tuple[str, str], dict[str, int]] = {}
    for _, row in master.iterrows():
        w = clean_player_name(row.get("winner_name"))
        l = clean_player_name(row.get("loser_name"))
        if not w or not l:
            continue
        key = tuple(sorted([w, l]))
        if key not in store:
            store[key] = {key[0]: 0, key[1]: 0}
        store[key][w] = int(store[key].get(w, 0)) + 1
    return store


def resolve_player_state(player: str, surface: str, state_df: pd.DataFrame) -> dict[str, object]:
    player_clean = clean_player_name(player)
    candidate = state_df[(state_df["player_clean"] == player_clean) & (state_df["surface"] == surface)]

    if candidate.empty:
        candidate = state_df[(state_df["player_clean"] == player_clean) & (state_df["surface"] == "ANY")]
    if candidate.empty:
        candidate = state_df[state_df["player_clean"] == player_clean]

    if candidate.empty:
        out = dict(DEFAULT_STATE)
        out["player"] = player
        out["player_clean"] = player_clean
        out["unresolved"] = True
        return out

    row = candidate.sort_values("match_date").iloc[-1].to_dict()
    merged = dict(DEFAULT_STATE)
    merged.update(row)
    merged["player"] = player
    merged["player_clean"] = player_clean
    merged["unresolved"] = False
    return merged


def build_feature_rows(
    upcoming_df: pd.DataFrame,
    state_df: pd.DataFrame,
    h2h_lookup: dict[tuple[str, str], dict[str, int]],
    elo_payload: dict | None = None,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    elo_payload = elo_payload or {}

    for _, match in upcoming_df.iterrows():
        p1 = str(match["p1"])
        p2 = str(match["p2"])
        surface = normalize_surface(match.get("surface", "Hard"))
        commence = pd.to_datetime(match.get("commence_time"), errors="coerce")

        s1 = overlay_post_match_elo(
            resolve_player_state(p1, surface, state_df), elo_payload, surface
        )
        s2 = overlay_post_match_elo(
            resolve_player_state(p2, surface, state_df), elo_payload, surface
        )

        p1_clean = s1["player_clean"]
        p2_clean = s2["player_clean"]
        key = tuple(sorted([p1_clean, p2_clean]))
        h2h = h2h_lookup.get(key, {key[0]: 0, key[1]: 0})
        h2h_diff = float(h2h.get(p1_clean, 0) - h2h.get(p2_clean, 0))

        last1 = pd.to_datetime(s1.get("match_date"), errors="coerce")
        last2 = pd.to_datetime(s2.get("match_date"), errors="coerce")
        if pd.notna(commence) and pd.notna(last1):
            ds1 = max(0.0, float((commence - last1).days))
        else:
            ds1 = float(s1.get("days_since_last_match", 14.0))
        if pd.notna(commence) and pd.notna(last2):
            ds2 = max(0.0, float((commence - last2).days))
        else:
            ds2 = float(s2.get("days_since_last_match", 14.0))

        hand1 = str(s1.get("hand", "R")).upper()[:1]
        hand2 = str(s2.get("hand", "R")).upper()[:1]

        rows.append(
            {
                "event_id": match.get("event_id"),
                "sport_key": match.get("sport_key"),
                "commence_time": commence,
                "surface": surface,
                "p1": p1,
                "p2": p2,
                "p1_best_odds": float(match.get("p1_best_odds")),
                "p2_best_odds": float(match.get("p2_best_odds")),
                "surface_elo_diff": float(s1["pre_surface_elo"] - s2["pre_surface_elo"]),
                "overall_elo_diff": float(s1["pre_overall_elo"] - s2["pre_overall_elo"]),
                "blended_elo_diff": float(s1["pre_blended_elo"] - s2["pre_blended_elo"]),
                "rank_diff": float(s2["rank"] - s1["rank"]),
                "age_diff": float(s1["age"] - s2["age"]),
                "height_diff": float(s1["height"] - s2["height"]),
                "lefty_advantage": float((hand1 == "L") - (hand2 == "L")),
                "rolling_win_rate_diff": float(s1["rolling_win_rate_20"] - s2["rolling_win_rate_20"]),
                "rolling_serve_win_diff": float(s1["rolling_serve_win_20"] - s2["rolling_serve_win_20"]),
                "rolling_return_win_diff": float(s1["rolling_return_win_20"] - s2["rolling_return_win_20"]),
                "rolling_bp_save_diff": float(s1["rolling_bp_save_20"] - s2["rolling_bp_save_20"]),
                "rolling_bp_conv_diff": float(s1["rolling_bp_conv_20"] - s2["rolling_bp_conv_20"]),
                "h2h_diff": h2h_diff,
                "fatigue_diff": float(ds1 - ds2),
                "p1_unresolved": bool(s1.get("unresolved")),
                "p2_unresolved": bool(s2.get("unresolved")),
            }
        )

    return pd.DataFrame(rows)


def generate_bets(
    scored_df: pd.DataFrame,
    bankroll: float,
    min_prob: float,
    max_prob: float,
    min_edge: float,
    kelly_fraction: float,
    min_stake: float,
    max_stake: float,
    parlay_min_edge: float,
    *,
    enable_parlays: bool = False,
    min_odds: float = 1.40,
    max_odds: float = 2.50,
    paper_unit_stake: float = 1.0,
) -> pd.DataFrame:
    bets: list[dict[str, object]] = []

    for _, row in scored_df.iterrows():
        p1_prob = float(row["p1_win_prob"])
        p2_prob = 1.0 - p1_prob

        if p1_prob >= 0.5:
            side = "p1"
            bet_on = row["p1"]
            opponent = row["p2"]
            our_prob = p1_prob
            odds = float(row["p1_best_odds"])
        else:
            side = "p2"
            bet_on = row["p2"]
            opponent = row["p1"]
            our_prob = p2_prob
            odds = float(row["p2_best_odds"])

        fair_p1, fair_p2 = remove_vig_two_way(row["p1_best_odds"], row["p2_best_odds"])
        bookie_implied = fair_p1 if side == "p1" else fair_p2

        edge = float(our_prob - bookie_implied)
        if not (min_prob <= our_prob <= max_prob):
            continue
        if edge < min_edge:
            continue
        if not (min_odds <= odds <= max_odds):
            continue
        if bool(row.get("p1_unresolved")) or bool(row.get("p2_unresolved")):
            continue
        sport_key = str(row.get("sport_key") or "")
        if sport_key and not is_atp_singles_sport_key(sport_key):
            continue

        stake = calculate_kelly_stake(
            bankroll=bankroll,
            win_prob=our_prob,
            decimal_odds=odds,
            fraction=kelly_fraction,
            min_stake=min_stake,
            max_stake=max_stake,
        )
        if stake <= 0:
            continue

        bet_id = f"{pd.Timestamp.now('UTC').strftime('%Y%m%d')}-{str(row.get('event_id', 'na'))}-{side}"
        bets.append(
            {
                "bet_id": bet_id,
                "generated_at": pd.Timestamp.now('UTC').isoformat(),
                "event_id": row.get("event_id"),
                "sport_key": row.get("sport_key"),
                "commence_time": row.get("commence_time"),
                "surface": row.get("surface"),
                "match": f"{row['p1']} vs {row['p2']}",
                "bet_on": bet_on,
                "opponent": opponent,
                "our_prob": round(our_prob * 100.0, 2),
                "bookie_implied": round(bookie_implied * 100.0, 2),
                "edge_pct": round(edge * 100.0, 2),
                "odds": odds,
                "stake": round(float(stake), 2),
                "paper_stake_units": float(paper_unit_stake),
                "type": "Single (Value)",
                "p1_prob": round(p1_prob, 6),
                "p2_prob": round(p2_prob, 6),
            }
        )

    result = pd.DataFrame(bets)
    if result.empty:
        cols = BET_OUTPUT_COLUMNS + ["paper_stake_units"]
        return pd.DataFrame(columns=cols)

    if enable_parlays:
        high_edge = result[result["edge_pct"] > (parlay_min_edge * 100.0)].sort_values(
            "edge_pct", ascending=False
        )
        if len(high_edge) >= 2:
            legs = high_edge.head(2)
            parlay_prob = float(
                (legs.iloc[0]["our_prob"] / 100.0) * (legs.iloc[1]["our_prob"] / 100.0)
            )
            parlay_odds = float(legs.iloc[0]["odds"] * legs.iloc[1]["odds"])
            parlay_stake = round(min(20.0, bankroll * 0.03), 2)

            leg_names = " + ".join(legs["bet_on"].astype(str).tolist())
            result = pd.concat(
                [
                    result,
                    pd.DataFrame(
                        [
                            {
                                "bet_id": f"{pd.Timestamp.now('UTC').strftime('%Y%m%d')}-parlay-2leg",
                                "generated_at": pd.Timestamp.now("UTC").isoformat(),
                                "event_id": "PARLAY",
                                "sport_key": "multi",
                                "commence_time": pd.NaT,
                                "surface": "mixed",
                                "match": f"PARLAY 2-leg: {leg_names}",
                                "bet_on": "PARLAY",
                                "opponent": "",
                                "our_prob": round(parlay_prob * 100.0, 2),
                                "bookie_implied": np.nan,
                                "edge_pct": np.nan,
                                "odds": round(parlay_odds, 3),
                                "stake": parlay_stake,
                                "paper_stake_units": float(paper_unit_stake),
                                "type": "Multi",
                                "p1_prob": np.nan,
                                "p2_prob": np.nan,
                            }
                        ]
                    ),
                ],
                ignore_index=True,
            )

    out_cols = BET_OUTPUT_COLUMNS + (
        ["paper_stake_units"] if "paper_stake_units" not in BET_OUTPUT_COLUMNS else []
    )
    for col in out_cols:
        if col not in result.columns:
            result[col] = np.nan
    return result.reindex(columns=out_cols)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score upcoming matches and output value bets")
    parser.add_argument("--upcoming", default=str(settings.upcoming_path))
    parser.add_argument("--state", default=str(settings.player_state_path))
    parser.add_argument("--master", default=str(settings.master_matches_path))
    parser.add_argument("--model", default=str(settings.model_artifact_path))
    parser.add_argument("--out", default=str(settings.todays_bets_path))
    parser.add_argument("--min-prob", type=float, default=settings.min_value_prob)
    parser.add_argument("--max-prob", type=float, default=settings.max_value_prob)
    parser.add_argument("--min-edge", type=float, default=settings.min_edge)
    parser.add_argument("--parlay-min-edge", type=float, default=settings.parlay_min_edge)
    parser.add_argument("--kelly-fraction", type=float, default=settings.kelly_fraction)
    parser.add_argument("--min-stake", type=float, default=settings.min_stake)
    parser.add_argument("--max-stake", type=float, default=settings.max_stake)
    parser.add_argument("--min-odds", type=float, default=settings.min_bet_odds)
    parser.add_argument("--max-odds", type=float, default=settings.max_bet_odds)
    parser.add_argument(
        "--enable-parlays",
        action="store_true",
        default=settings.enable_parlays,
        help="Enable 2-leg parlays (off by default — historically unprofitable)",
    )
    args = parser.parse_args()

    artifact = load_artifact(Path(args.model))
    model = artifact["model"]
    feature_columns: list[str] = artifact["feature_columns"]

    upcoming = load_upcoming(Path(args.upcoming))
    if upcoming.empty:
        _print("No upcoming matches available in upcoming.csv")
        pd.DataFrame(columns=BET_OUTPUT_COLUMNS).to_csv(args.out, index=False)
        return

    state_df = load_player_state(Path(args.state))
    h2h_lookup = build_h2h_lookup(Path(args.master))
    elo_payload = load_surface_elo(settings.surface_elo_path)

    scored = build_feature_rows(upcoming, state_df, h2h_lookup, elo_payload=elo_payload)

    # Market fair P(p1) for residual/blend path
    market_fair = []
    for _, row in scored.iterrows():
        a, b = remove_vig_two_way(row.get("p1_best_odds"), row.get("p2_best_odds"))
        if np.isfinite(a) and np.isfinite(b) and a + b > 0:
            market_fair.append(float(a))
        else:
            market_fair.append(0.5)
    scored["market_fair_p1"] = market_fair

    for col in feature_columns:
        if col not in scored.columns:
            scored[col] = 0.5 if col == "market_fair_p1" else 0.0

    X = scored[feature_columns].to_numpy(dtype=float)
    raw = model.predict_proba(X)[:, 1]
    iso = artifact.get("isotonic")
    if iso is not None and artifact.get("use_isotonic", True):
        try:
            raw = np.clip(iso.predict(raw), 1e-6, 1 - 1e-6)
        except Exception:  # noqa: BLE001
            pass
    blend_w = float(artifact.get("market_blend_weight", 0.0) or 0.0)
    if artifact.get("use_market_blend", False) and blend_w > 0:
        market = scored["market_fair_p1"].to_numpy(dtype=float)
        p1_probs = np.clip((1.0 - blend_w) * raw + blend_w * market, 1e-6, 1 - 1e-6)
    else:
        p1_probs = raw
    scored["p1_win_prob"] = p1_probs
    scored["p2_win_prob"] = 1.0 - p1_probs
    scored["model_prob_raw"] = raw

    scored_path = settings.data_dir / "upcoming_scored.csv"
    scored.to_csv(scored_path, index=False)
    predictions_added = append_prediction_history(scored)

    bankroll = get_current_bankroll(settings.bankroll_path, fallback=settings.starting_bankroll)
    bets = generate_bets(
        scored_df=scored,
        bankroll=bankroll,
        min_prob=args.min_prob,
        max_prob=args.max_prob,
        min_edge=args.min_edge,
        kelly_fraction=args.kelly_fraction,
        min_stake=args.min_stake,
        max_stake=args.max_stake,
        parlay_min_edge=args.parlay_min_edge,
        enable_parlays=bool(args.enable_parlays),
        min_odds=args.min_odds,
        max_odds=args.max_odds,
        paper_unit_stake=settings.paper_unit_stake,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bets.to_csv(out_path, index=False)

    _print(f"Scored matches: {len(scored)} -> {scored_path}")
    _print(f"Prediction history added: {predictions_added} -> {settings.prediction_history_path}")
    _print(f"Value bets found: {len(bets)} -> {out_path}")


if __name__ == "__main__":
    main()




