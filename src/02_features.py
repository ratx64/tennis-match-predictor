from __future__ import annotations

import argparse
import gc
import hashlib
import os
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from config import settings
from src.utils import (
    clean_player_name,
    is_atp_tour_level,
    is_futures_level,
    normalize_surface,
)

MODEL_FEATURE_COLUMNS = [
    "surface_elo_diff",
    "overall_elo_diff",
    "blended_elo_diff",
    "rank_diff",
    "age_diff",
    "height_diff",
    "lefty_advantage",
    "rolling_win_rate_diff",
    "rolling_serve_win_diff",
    "rolling_return_win_diff",
    "rolling_bp_save_diff",
    "rolling_bp_conv_diff",
    "h2h_diff",
    "fatigue_diff",
    # Market prior used by train/backtest/predict (derived from book implied/odds).
    "market_fair_p1",
]

MODEL_TABLE_COLUMNS = [
    "match_id",
    "match_date",
    "surface",
    "p1",
    "p2",
    "target",
    "p1_odds",
    "p2_odds",
    "p1_bookie_implied",
    "p2_bookie_implied",
] + MODEL_FEATURE_COLUMNS


def _print(msg: str) -> None:
    print(f"[02_features] {msg}")


def _safe_div(num: pd.Series | float, den: pd.Series | float) -> pd.Series | float:
    return np.where(pd.to_numeric(den, errors="coerce") > 0, pd.to_numeric(num, errors="coerce") / pd.to_numeric(den, errors="coerce"), np.nan)


def _to_float(value: object) -> float:
    numeric = pd.to_numeric(value, errors="coerce")
    return float(numeric) if pd.notna(numeric) else float("nan")


_MASTER_KEEP_COLS = [
    "match_date",
    "surface",
    "winner_name",
    "loser_name",
    "winner_rank",
    "loser_rank",
    "winner_age",
    "loser_age",
    "winner_ht",
    "loser_ht",
    "winner_hand",
    "loser_hand",
    "w_svpt",
    "l_svpt",
    "w_1stWon",
    "l_1stWon",
    "w_2ndWon",
    "l_2ndWon",
    "w_bpSaved",
    "l_bpSaved",
    "w_bpFaced",
    "l_bpFaced",
    "minutes",
    # master_matches.csv (01_data_pull) writes best_odds_* / fair_prob_*.
    # w_odds / p1_odds are kept as aliases if an older extract still uses them.
    "best_odds_w",
    "best_odds_l",
    "fair_prob_w",
    "fair_prob_l",
    "w_odds",
    "l_odds",
    "p1_odds",
    "p2_odds",
    "source",
    "tourney_level",
    "tourney_name",
    "round",
    "match_num",
    "score",
    "best_of",
]


def load_master(path: Path, since_year: int | None = None) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Master matches file not found: {path}. Run src/01_data_pull.py first.")

    # Read only columns we need when present — keeps peak RSS down on 1M+ row masters.
    header = pd.read_csv(path, nrows=0)
    usecols = [c for c in _MASTER_KEEP_COLS if c in header.columns]
    if "match_date" not in usecols:
        usecols = None
    df = pd.read_csv(path, low_memory=False, usecols=usecols)
    df["match_date"] = pd.to_datetime(df["match_date"], errors="coerce")
    df = df.dropna(subset=["match_date", "winner_name", "loser_name"])
    if since_year and since_year > 0:
        before = len(df)
        df = df[df["match_date"].dt.year >= int(since_year)]
        _print(f"Filtered master to since_year={since_year}: {before} -> {len(df)} rows")
    df["surface"] = df.get("surface", "Hard").map(normalize_surface)
    df = df.sort_values("match_date").reset_index(drop=True)

    numeric_cols = [
        "winner_rank",
        "loser_rank",
        "winner_age",
        "loser_age",
        "winner_ht",
        "loser_ht",
        "w_svpt",
        "l_svpt",
        "w_1stWon",
        "l_1stWon",
        "w_2ndWon",
        "l_2ndWon",
        "w_bpSaved",
        "l_bpSaved",
        "w_bpFaced",
        "l_bpFaced",
        "minutes",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan

    if "winner_hand" not in df.columns:
        df["winner_hand"] = np.nan
    if "loser_hand" not in df.columns:
        df["loser_hand"] = np.nan

    df["winner_clean"] = df["winner_name"].map(clean_player_name)
    df["loser_clean"] = df["loser_name"].map(clean_player_name)

    round_rank = {
        "R128": 1,
        "R64": 2,
        "R32": 3,
        "R16": 4,
        "QF": 5,
        "Q": 5,
        "SF": 6,
        "F": 7,
        "RR": 3,
        "BR": 6,
    }
    if "round" in df.columns:
        df["_round_rank"] = (
            df["round"].astype(str).str.strip().str.upper().map(round_rank).fillna(4)
        )
    else:
        df["_round_rank"] = 4
    if "match_num" in df.columns:
        df["match_num"] = pd.to_numeric(df["match_num"], errors="coerce").fillna(0)
    else:
        df["match_num"] = 0
    df = df.sort_values(["match_date", "_round_rank", "match_num"]).reset_index(drop=True)
    df = df.drop(columns=["_round_rank"])
    return df


def add_pre_match_elo(df: pd.DataFrame, k_factor: float = 32.0, base_elo: float = 1500.0) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    surface_elo: dict[str, dict[str, float]] = defaultdict(dict)
    overall_elo: dict[str, float] = defaultdict(lambda: base_elo)

    n = len(df)
    w_surface_pre = np.empty(n, dtype=np.float32)
    l_surface_pre = np.empty(n, dtype=np.float32)
    w_overall_pre = np.empty(n, dtype=np.float32)
    l_overall_pre = np.empty(n, dtype=np.float32)

    # itertuples is far cheaper than iterrows on ~1M rows and avoids Series churn.
    for i, row in enumerate(df.itertuples(index=False)):
        surface = row.surface
        w = row.winner_clean
        l = row.loser_clean

        surf_map = surface_elo[surface]
        w_s = float(surf_map.get(w, base_elo))
        l_s = float(surf_map.get(l, base_elo))
        w_o = float(overall_elo[w])
        l_o = float(overall_elo[l])

        w_surface_pre[i] = w_s
        l_surface_pre[i] = l_s
        w_overall_pre[i] = w_o
        l_overall_pre[i] = l_o

        exp_w_s = 1.0 / (1.0 + (10.0 ** ((l_s - w_s) / 400.0)))
        exp_w_o = 1.0 / (1.0 + (10.0 ** ((l_o - w_o) / 400.0)))

        surf_map[w] = w_s + k_factor * (1.0 - exp_w_s)
        surf_map[l] = l_s + k_factor * (0.0 - exp_w_s)
        overall_elo[w] = w_o + k_factor * (1.0 - exp_w_o)
        overall_elo[l] = l_o + k_factor * (0.0 - exp_w_o)

    out = df
    out["w_surface_elo_pre"] = w_surface_pre
    out["l_surface_elo_pre"] = l_surface_pre
    out["w_overall_elo_pre"] = w_overall_pre
    out["l_overall_elo_pre"] = l_overall_pre
    out["w_blended_elo_pre"] = 0.5 * out["w_surface_elo_pre"] + 0.5 * out["w_overall_elo_pre"]
    out["l_blended_elo_pre"] = 0.5 * out["l_surface_elo_pre"] + 0.5 * out["l_overall_elo_pre"]

    packed_surface = {surface: dict(players) for surface, players in surface_elo.items()}
    packed_surface["_overall"] = dict(overall_elo)
    return out, packed_surface


def add_pre_match_h2h(df: pd.DataFrame) -> pd.DataFrame:
    h2h_store: dict[tuple[str, str], dict[str, int]] = defaultdict(dict)

    n = len(df)
    w_pre = np.empty(n, dtype=np.int16)
    l_pre = np.empty(n, dtype=np.int16)

    for i, row in enumerate(df.itertuples(index=False)):
        w = row.winner_clean
        l = row.loser_clean
        key = (w, l) if w <= l else (l, w)
        bucket = h2h_store[key]

        w_pre[i] = int(bucket.get(w, 0))
        l_pre[i] = int(bucket.get(l, 0))
        bucket[w] = int(bucket.get(w, 0)) + 1

    out = df
    out["w_h2h_pre"] = w_pre
    out["l_h2h_pre"] = l_pre
    return out


def build_player_long(df: pd.DataFrame) -> pd.DataFrame:
    enriched = df
    enriched["match_id"] = np.arange(len(enriched), dtype=np.int32)

    winner = pd.DataFrame(
        {
            "match_id": enriched["match_id"],
            "match_date": enriched["match_date"],
            "surface": enriched["surface"],
            "player": enriched["winner_name"],
            "player_clean": enriched["winner_clean"],
            "opponent": enriched["loser_name"],
            "opponent_clean": enriched["loser_clean"],
            "won": 1,
            "rank": enriched["winner_rank"],
            "age": enriched["winner_age"],
            "height": enriched["winner_ht"],
            "hand": enriched["winner_hand"],
            "minutes": enriched["minutes"],
            "svpt": enriched["w_svpt"],
            "serve_pts_won": enriched["w_1stWon"].fillna(0) + enriched["w_2ndWon"].fillna(0),
            "opp_svpt": enriched["l_svpt"],
            "opp_serve_pts_won": enriched["l_1stWon"].fillna(0) + enriched["l_2ndWon"].fillna(0),
            "bp_saved": enriched["w_bpSaved"],
            "bp_faced": enriched["w_bpFaced"],
            "opp_bp_saved": enriched["l_bpSaved"],
            "opp_bp_faced": enriched["l_bpFaced"],
            "pre_surface_elo": enriched["w_surface_elo_pre"],
            "pre_overall_elo": enriched["w_overall_elo_pre"],
            "pre_blended_elo": enriched["w_blended_elo_pre"],
            "pre_h2h": enriched["w_h2h_pre"],
        }
    )

    loser = pd.DataFrame(
        {
            "match_id": enriched["match_id"],
            "match_date": enriched["match_date"],
            "surface": enriched["surface"],
            "player": enriched["loser_name"],
            "player_clean": enriched["loser_clean"],
            "opponent": enriched["winner_name"],
            "opponent_clean": enriched["winner_clean"],
            "won": 0,
            "rank": enriched["loser_rank"],
            "age": enriched["loser_age"],
            "height": enriched["loser_ht"],
            "hand": enriched["loser_hand"],
            "minutes": enriched["minutes"],
            "svpt": enriched["l_svpt"],
            "serve_pts_won": enriched["l_1stWon"].fillna(0) + enriched["l_2ndWon"].fillna(0),
            "opp_svpt": enriched["w_svpt"],
            "opp_serve_pts_won": enriched["w_1stWon"].fillna(0) + enriched["w_2ndWon"].fillna(0),
            "bp_saved": enriched["l_bpSaved"],
            "bp_faced": enriched["l_bpFaced"],
            "opp_bp_saved": enriched["w_bpSaved"],
            "opp_bp_faced": enriched["w_bpFaced"],
            "pre_surface_elo": enriched["l_surface_elo_pre"],
            "pre_overall_elo": enriched["l_overall_elo_pre"],
            "pre_blended_elo": enriched["l_blended_elo_pre"],
            "pre_h2h": enriched["l_h2h_pre"],
        }
    )

    long_df = pd.concat([winner, loser], ignore_index=True)
    long_df = long_df.sort_values(["player_clean", "surface", "match_date", "match_id"]).reset_index(drop=True)

    long_df["serve_win_pct"] = _safe_div(long_df["serve_pts_won"], long_df["svpt"])
    long_df["return_pts_won"] = long_df["opp_svpt"].fillna(0) - long_df["opp_serve_pts_won"].fillna(0)
    long_df["return_win_pct"] = _safe_div(long_df["return_pts_won"], long_df["opp_svpt"])
    long_df["bp_save_pct"] = _safe_div(long_df["bp_saved"], long_df["bp_faced"])
    long_df["bp_conv_won"] = long_df["opp_bp_faced"].fillna(0) - long_df["opp_bp_saved"].fillna(0)
    long_df["bp_conv_pct"] = _safe_div(long_df["bp_conv_won"], long_df["opp_bp_faced"])

    group_surface = long_df.groupby(["player_clean", "surface"], sort=False)
    long_df["rolling_win_rate_20"] = group_surface["won"].transform(lambda s: s.shift(1).rolling(20, min_periods=3).mean())
    long_df["rolling_serve_win_20"] = group_surface["serve_win_pct"].transform(lambda s: s.shift(1).rolling(20, min_periods=3).mean())
    long_df["rolling_return_win_20"] = group_surface["return_win_pct"].transform(lambda s: s.shift(1).rolling(20, min_periods=3).mean())
    long_df["rolling_bp_save_20"] = group_surface["bp_save_pct"].transform(lambda s: s.shift(1).rolling(20, min_periods=3).mean())
    long_df["rolling_bp_conv_20"] = group_surface["bp_conv_pct"].transform(lambda s: s.shift(1).rolling(20, min_periods=3).mean())

    by_player = long_df.groupby("player_clean", sort=False)
    long_df["days_since_last_match"] = by_player["match_date"].diff().dt.days
    long_df["days_since_last_match"] = long_df["days_since_last_match"].fillna(14).clip(lower=0, upper=90)

    for col, default in [
        ("rolling_win_rate_20", 0.5),
        ("rolling_serve_win_20", 0.60),
        ("rolling_return_win_20", 0.38),
        ("rolling_bp_save_20", 0.60),
        ("rolling_bp_conv_20", 0.35),
    ]:
        long_df[col] = pd.to_numeric(long_df[col], errors="coerce").fillna(default)

    long_df["rank"] = pd.to_numeric(long_df["rank"], errors="coerce").fillna(200)
    long_df["age"] = pd.to_numeric(long_df["age"], errors="coerce").fillna(27)
    long_df["height"] = pd.to_numeric(long_df["height"], errors="coerce").fillna(185)
    long_df["hand"] = long_df["hand"].fillna("R").astype(str).str.upper().str[0]

    return long_df


def build_model_table(master: pd.DataFrame, long_df: pd.DataFrame) -> pd.DataFrame:
    side_cols = [
        "match_id",
        "player",
        "player_clean",
        "rank",
        "age",
        "height",
        "hand",
        "pre_surface_elo",
        "pre_overall_elo",
        "pre_blended_elo",
        "rolling_win_rate_20",
        "rolling_serve_win_20",
        "rolling_return_win_20",
        "rolling_bp_save_20",
        "rolling_bp_conv_20",
        "pre_h2h",
        "days_since_last_match",
    ]

    w = long_df[long_df["won"] == 1][side_cols].copy()
    l = long_df[long_df["won"] == 0][side_cols].copy()
    w = w.rename(columns={c: f"w_{c}" for c in w.columns if c != "match_id"})
    l = l.rename(columns={c: f"l_{c}" for c in l.columns if c != "match_id"})

    base = master.copy()
    base["match_id"] = np.arange(len(base))
    merged = base.merge(w, on="match_id", how="left").merge(l, on="match_id", how="left")

    def _row(p1: str, p2: str, target: int, src: pd.Series) -> dict[str, object]:
        p1_hand = str(src[f"{p1}_hand"]).upper()[:1]
        p2_hand = str(src[f"{p2}_hand"]).upper()[:1]
        p1_odds_col = "best_odds_w" if p1 == "w" else "best_odds_l"
        p2_odds_col = "best_odds_l" if p1 == "w" else "best_odds_w"
        p1_fair_col = "fair_prob_w" if p1 == "w" else "fair_prob_l"
        p2_fair_col = "fair_prob_l" if p1 == "w" else "fair_prob_w"
        return {
            "match_id": int(src["match_id"]),
            "match_date": src["match_date"],
            "surface": src["surface"],
            "p1": src[f"{p1}_player"],
            "p2": src[f"{p2}_player"],
            "target": int(target),
            "p1_odds": _to_float(src.get(p1_odds_col)),
            "p2_odds": _to_float(src.get(p2_odds_col)),
            "p1_bookie_implied": _to_float(src.get(p1_fair_col)),
            "p2_bookie_implied": _to_float(src.get(p2_fair_col)),
            "market_fair_p1": (
                (
                    lambda p1_f, p2_f: (
                        p1_f / (p1_f + p2_f)
                        if np.isfinite(p1_f) and np.isfinite(p2_f) and (p1_f + p2_f) > 0
                        else float("nan")
                    )
                )(_to_float(src.get(p1_fair_col)), _to_float(src.get(p2_fair_col)))
            ),
            "surface_elo_diff": float(src[f"{p1}_pre_surface_elo"] - src[f"{p2}_pre_surface_elo"]),
            "overall_elo_diff": float(src[f"{p1}_pre_overall_elo"] - src[f"{p2}_pre_overall_elo"]),
            "blended_elo_diff": float(src[f"{p1}_pre_blended_elo"] - src[f"{p2}_pre_blended_elo"]),
            "rank_diff": float(src[f"{p2}_rank"] - src[f"{p1}_rank"]),
            "age_diff": float(src[f"{p1}_age"] - src[f"{p2}_age"]),
            "height_diff": float(src[f"{p1}_height"] - src[f"{p2}_height"]),
            "lefty_advantage": float((p1_hand == "L") - (p2_hand == "L")),
            "rolling_win_rate_diff": float(src[f"{p1}_rolling_win_rate_20"] - src[f"{p2}_rolling_win_rate_20"]),
            "rolling_serve_win_diff": float(src[f"{p1}_rolling_serve_win_20"] - src[f"{p2}_rolling_serve_win_20"]),
            "rolling_return_win_diff": float(src[f"{p1}_rolling_return_win_20"] - src[f"{p2}_rolling_return_win_20"]),
            "rolling_bp_save_diff": float(src[f"{p1}_rolling_bp_save_20"] - src[f"{p2}_rolling_bp_save_20"]),
            "rolling_bp_conv_diff": float(src[f"{p1}_rolling_bp_conv_20"] - src[f"{p2}_rolling_bp_conv_20"]),
            "h2h_diff": float(src[f"{p1}_pre_h2h"] - src[f"{p2}_pre_h2h"]),
            "fatigue_diff": float(src[f"{p1}_days_since_last_match"] - src[f"{p2}_days_since_last_match"]),
        }

    records: list[dict[str, object]] = []
    skipped_tier = 0
    for _, row in merged.iterrows():
        has_odds = np.isfinite(_to_float(row.get("best_odds_w"))) and np.isfinite(
            _to_float(row.get("best_odds_l"))
        )
        level = row.get("tourney_level") if "tourney_level" in merged.columns else None
        tour_ok = is_atp_tour_level(level) or (
            has_odds and (level is None or str(level).strip().lower() in {"", "nan", "none"})
        )
        if not tour_ok or not has_odds:
            skipped_tier += 1
            continue
        token = f"{int(row['match_id'])}|{row['match_date']}"
        use_winner_as_p1 = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % 2 == 0
        if use_winner_as_p1:
            records.append(_row("w", "l", 1, row))
        else:
            records.append(_row("l", "w", 0, row))
    if skipped_tier:
        _print(f"Dropped {skipped_tier} non-ATP-tour or no-odds rows from model table")

    if not records:
        return pd.DataFrame(columns=MODEL_TABLE_COLUMNS)

    model_df = pd.DataFrame(records)
    model_df = model_df.dropna(subset=["match_date", "p1", "p2"]).copy()
    # Fill market prior gaps from decimal odds when fair probs were missing.
    if "market_fair_p1" in model_df.columns:
        need = model_df["market_fair_p1"].isna()
        if need.any():
            from src.utils import remove_vig_two_way

            for idx in model_df.index[need]:
                a, b = remove_vig_two_way(model_df.at[idx, "p1_odds"], model_df.at[idx, "p2_odds"])
                if np.isfinite(a) and np.isfinite(b) and a + b > 0:
                    model_df.at[idx, "market_fair_p1"] = float(a)
        model_df["market_fair_p1"] = pd.to_numeric(model_df["market_fair_p1"], errors="coerce").fillna(0.5)
        model_df["market_fair_p1"] = model_df["market_fair_p1"].clip(0.01, 0.99)
    for col in MODEL_TABLE_COLUMNS:
        if col not in model_df.columns:
            model_df[col] = np.nan
    model_df = model_df[MODEL_TABLE_COLUMNS]
    model_df = model_df.sort_values("match_date").reset_index(drop=True)
    return model_df


def _overlay_post_match_elo(state: pd.DataFrame, elo_payload: dict | None) -> pd.DataFrame:
    """Replace pre-match tail Elo with post-match values from the pickle snapshot."""
    if not elo_payload or state.empty:
        return state
    out = state.copy()
    out["pre_overall_elo"] = pd.to_numeric(out["pre_overall_elo"], errors="coerce").astype("float64")
    out["pre_surface_elo"] = pd.to_numeric(out["pre_surface_elo"], errors="coerce").astype("float64")
    out["pre_blended_elo"] = pd.to_numeric(out["pre_blended_elo"], errors="coerce").astype("float64")
    overall = elo_payload.get("_overall") or {}
    mapped_overall = out["player_clean"].map(overall)
    out["pre_overall_elo"] = pd.to_numeric(mapped_overall, errors="coerce").fillna(
        out["pre_overall_elo"]
    )
    for surf, idx in out.groupby("surface", sort=False).groups.items():
        if str(surf).upper() == "ANY":
            out.loc[idx, "pre_surface_elo"] = out.loc[idx, "pre_overall_elo"]
            continue
        smap = elo_payload.get(surf) or {}
        mapped = out.loc[idx, "player_clean"].map(smap)
        out.loc[idx, "pre_surface_elo"] = pd.to_numeric(mapped, errors="coerce").fillna(
            out.loc[idx, "pre_surface_elo"]
        )
    out["pre_blended_elo"] = 0.5 * pd.to_numeric(out["pre_surface_elo"], errors="coerce") + 0.5 * pd.to_numeric(
        out["pre_overall_elo"], errors="coerce"
    )
    return out


def build_player_state(
    long_df: pd.DataFrame, elo_payload: dict | None = None
) -> pd.DataFrame:
    state_cols = [
        "player",
        "player_clean",
        "surface",
        "match_date",
        "rank",
        "age",
        "height",
        "hand",
        "pre_surface_elo",
        "pre_overall_elo",
        "pre_blended_elo",
        "rolling_win_rate_20",
        "rolling_serve_win_20",
        "rolling_return_win_20",
        "rolling_bp_save_20",
        "rolling_bp_conv_20",
        "days_since_last_match",
    ]

    # Live state must include the last completed match. Training rows still use
    # shift(1) rolling columns on long_df; this copy does not.
    post = long_df.copy()
    g_surf = post.groupby(["player_clean", "surface"], sort=False)
    post["rolling_win_rate_20"] = g_surf["won"].transform(
        lambda s: s.rolling(20, min_periods=1).mean()
    )
    post["rolling_serve_win_20"] = g_surf["serve_win_pct"].transform(
        lambda s: s.rolling(20, min_periods=1).mean()
    )
    post["rolling_return_win_20"] = g_surf["return_win_pct"].transform(
        lambda s: s.rolling(20, min_periods=1).mean()
    )
    post["rolling_bp_save_20"] = g_surf["bp_save_pct"].transform(
        lambda s: s.rolling(20, min_periods=1).mean()
    )
    post["rolling_bp_conv_20"] = g_surf["bp_conv_pct"].transform(
        lambda s: s.rolling(20, min_periods=1).mean()
    )

    latest_surface = (
        post.sort_values(["player_clean", "surface", "match_date"])
        .groupby(["player_clean", "surface"], as_index=False)
        .tail(1)[state_cols]
        .reset_index(drop=True)
    )

    latest_overall = (
        post.sort_values(["player_clean", "match_date"])
        .groupby("player_clean", as_index=False)
        .tail(1)[state_cols]
        .copy()
        .reset_index(drop=True)
    )
    latest_overall["surface"] = "ANY"

    state = pd.concat([latest_surface, latest_overall], ignore_index=True)
    return _overlay_post_match_elo(state, elo_payload)


def save_surface_elo_pickle(surface_elo_payload: dict[str, dict[str, float]]) -> None:
    settings.surface_elo_path.parent.mkdir(parents=True, exist_ok=True)
    with settings.surface_elo_path.open("wb") as f:
        pickle.dump(surface_elo_payload, f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build model features and player state")
    parser.add_argument("--master", type=str, default=str(settings.master_matches_path))
    parser.add_argument(
        "--since-year",
        type=int,
        default=int(os.environ.get("FEATURES_SINCE_YEAR", "0") or 0),
        help="Optional earliest match year to keep (0 = all history). Env: FEATURES_SINCE_YEAR",
    )
    args = parser.parse_args()

    since_year = args.since_year if args.since_year and args.since_year > 0 else None
    master = load_master(Path(args.master), since_year=since_year)
    _print(f"Loaded master rows: {len(master)}")
    if master.empty:
        raise ValueError("master_matches.csv has 0 rows. Re-run src/01_data_pull.py and verify data parsing.")

    if "tourney_level" in master.columns:
        futures = master["tourney_level"].map(is_futures_level)
        n_fut = int(futures.fillna(False).sum())
        if n_fut:
            master = master.loc[~futures.fillna(False)].copy()
            _print(f"Dropped {n_fut} ITF/Futures rows from Elo/feature pool")

    master, elo_payload = add_pre_match_elo(master)
    gc.collect()
    master = add_pre_match_h2h(master)
    gc.collect()
    long_df = build_player_long(master)
    model_df = build_model_table(master, long_df)
    del master
    gc.collect()
    state_df = build_player_state(long_df, elo_payload)
    del long_df
    gc.collect()

    settings.model_matches_path.parent.mkdir(parents=True, exist_ok=True)
    model_df.to_csv(settings.model_matches_path, index=False)
    state_df.to_csv(settings.player_state_path, index=False)
    save_surface_elo_pickle(elo_payload)

    feature_spec = pd.DataFrame({"feature": MODEL_FEATURE_COLUMNS})
    feature_spec.to_csv(settings.data_dir / "feature_columns.csv", index=False)

    _print(f"Saved model table: {len(model_df)} rows -> {settings.model_matches_path}")
    _print(f"Saved player state: {len(state_df)} rows -> {settings.player_state_path}")
    _print(f"Saved surface Elo snapshot -> {settings.surface_elo_path}")


if __name__ == "__main__":
    main()
