#!/usr/bin/env python3
"""Print the tennis 100-bet gate token from raw ledger + backtest files.

Does not retune filters, raise stakes, retrain, call Odds API, or write ledgers.

Token rule (written; cluster cannot flip it by itself):
  STOP_PAPER         — paper 95% bootstrap CI is entirely below 0
  HOLD_FILTERS       — locked live-filter backtest CI is entirely below 0
                       and paper is not a clear loss
  CONTINUE_UNCHANGED — backtest CI is not entirely below 0, and paper is not
                       a clear loss
If the token from all paper rows disagrees with the token after dropping the
2026-12-12 cluster, emit HOLD_FILTERS (keep 1u, same band).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import settings  # noqa: E402

BOOTSTRAP_SEED = 0
BOOTSTRAP_DRAWS = 5000
CLUSTER_SETTLE_DATE = pd.Timestamp("2026-12-12", tz="UTC")
LOCKED = {
    "prob_min": 0.60,
    "prob_max": 0.99,
    "edge_min": 0.10,
    "odds_min": 1.40,
    "odds_max": 2.50,
    "parlays": False,
    "unit": 1.0,
}


def _load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _round(value: float | None, digits: int = 4) -> float | None:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return None
    return round(float(value), digits)


def paper_stats(df: pd.DataFrame, *, seed: int = BOOTSTRAP_SEED) -> dict[str, object]:
    if df.empty:
        return {
            "n": 0,
            "wins": 0,
            "losses": 0,
            "hit_rate": None,
            "roi": None,
            "pnl_units": None,
            "stake_units": None,
            "roi_ci_lo": None,
            "roi_ci_hi": None,
        }
    pnl = pd.to_numeric(df["paper_pnl_units"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    stake = pd.to_numeric(df["paper_stake_units"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    n = int(len(pnl))
    wins = int((df["result"].astype(str).str.lower() == "win").sum())
    losses = int((df["result"].astype(str).str.lower() == "loss").sum())
    stake_sum = float(stake.sum())
    pnl_sum = float(pnl.sum())
    roi = (pnl_sum / stake_sum) if stake_sum else None
    rng = np.random.default_rng(seed)
    # Mean pnl equals ROI when every stake is 1u; bootstrap the mean of pnl/stake_i
    # still, using pnl directly because live paper_stake_units is 1.0.
    draws = np.empty(BOOTSTRAP_DRAWS, dtype=float)
    for i in range(BOOTSTRAP_DRAWS):
        sample = pnl[rng.integers(0, n, n)]
        draws[i] = float(sample.mean())
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {
        "n": n,
        "wins": wins,
        "losses": losses,
        "hit_rate": _round(wins / n if n else None),
        "roi": _round(roi),
        "pnl_units": _round(pnl_sum),
        "stake_units": _round(stake_sum),
        "roi_ci_lo": _round(float(lo)),
        "roi_ci_hi": _round(float(hi)),
    }


def _sign(lo: float | None, hi: float | None) -> str:
    if lo is None or hi is None:
        return "missing"
    if hi < 0:
        return "neg"
    if lo > 0:
        return "pos"
    return "cross"


def decide_slice(paper: dict[str, object], backtest_hi: float | None) -> str:
    paper_sign = _sign(paper.get("roi_ci_lo"), paper.get("roi_ci_hi"))  # type: ignore[arg-type]
    if paper_sign == "neg":
        return "STOP_PAPER"
    if backtest_hi is not None and float(backtest_hi) < 0:
        return "HOLD_FILTERS"
    return "CONTINUE_UNCHANGED"


def _git_filter_lock() -> dict[str, str | None]:
    """fe5c683 (2026-08-14) set edge 0.10 / odds 1.40–2.50 / max_prob 0.99."""
    out: dict[str, str | None] = {
        "commit": None,
        "date": None,
        "subject": None,
    }
    try:
        raw = subprocess.check_output(
            [
                "git",
                "-C",
                str(ROOT),
                "log",
                "-1",
                "-S",
                'MIN_EDGE", "0.10',
                "--format=%h%x09%ad%x09%s",
                "--date=short",
                "--",
                "config.py",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return out
    if not raw:
        return out
    parts = raw.split("\t", 2)
    if len(parts) == 3:
        out["commit"], out["date"], out["subject"] = parts
    return out


def _prediction_close_columns(path: Path) -> dict[str, object]:
    if not path.exists():
        return {"path": str(path), "exists": False, "n": 0, "close_columns": []}
    header = pd.read_csv(path, nrows=0)
    cols = [c for c in header.columns]
    close_like = [
        c
        for c in cols
        if "close" in c.lower() or "clv" in c.lower() or "closing" in c.lower()
    ]
    n = 0
    with path.open(encoding="utf-8", errors="replace") as handle:
        n = max(sum(1 for _ in handle) - 1, 0)
    return {
        "path": str(path),
        "exists": True,
        "n": n,
        "columns": cols,
        "close_columns": close_like,
        "has_closing_odds": bool(close_like),
        "odds_at_prediction_only": ("p1_best_odds" in cols and not close_like),
    }


def main() -> int:
    live = {
        "prob_min": float(settings.min_value_prob),
        "prob_max": float(settings.max_value_prob),
        "edge_min": float(settings.min_edge),
        "odds_min": float(settings.min_bet_odds),
        "odds_max": float(settings.max_bet_odds),
        "parlays": bool(settings.enable_parlays),
        "unit": float(settings.paper_unit_stake),
    }
    if live != LOCKED:
        print(
            "REFUSE: live config filters drifted from the frozen 100-bet band; "
            "this script does not retune.",
            file=sys.stderr,
        )
        payload = {"token": None, "error": "filter_mismatch", "locked": LOCKED, "live": live}
        print(json.dumps(payload, sort_keys=True, indent=2))
        return 2

    paper = _load_csv(settings.paper_ledger_path)
    settled = _load_csv(settings.settled_bets_path)
    if paper.empty:
        print("REFUSE: paper_ledger.csv is empty", file=sys.stderr)
        return 2

    paper = paper.copy()
    paper["settled_at"] = pd.to_datetime(paper["settled_at"], errors="coerce", utc=True)
    paper["bet_date"] = pd.to_datetime(paper["bet_date"], errors="coerce")
    paper = paper.sort_values(["settled_at", "bet_id"], kind="mergesort").reset_index(drop=True)

    cluster_mask = paper["settled_at"].dt.normalize() == CLUSTER_SETTLE_DATE
    all_rows = paper
    first_97 = paper.iloc[:97] if len(paper) >= 97 else paper
    cluster = paper.loc[cluster_mask]
    without_cluster = paper.loc[~cluster_mask]

    summary_path = settings.data_dir / "backtest" / "filter_edge" / "summary.json"
    grid_path = settings.data_dir / "backtest" / "filter_edge" / "roi_grid.csv"
    live_hist_path = settings.data_dir / "backtest" / "paper_sims" / "live_hist_summary.json"
    edge = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    live_bt = edge.get("current_live_summary") or {}
    live_hist = json.loads(live_hist_path.read_text(encoding="utf-8")) if live_hist_path.exists() else {}

    stats_all = paper_stats(all_rows)
    stats_97 = paper_stats(first_97)
    stats_cluster = paper_stats(cluster)
    stats_wo = paper_stats(without_cluster)

    bt_lo = live_bt.get("roi_ci_lo")
    bt_hi = live_bt.get("roi_ci_hi")
    try:
        bt_hi_f = float(bt_hi) if bt_hi is not None else None
    except (TypeError, ValueError):
        bt_hi_f = None

    token_all = decide_slice(stats_all, bt_hi_f)
    token_wo = decide_slice(stats_wo, bt_hi_f)
    cluster_conflict = token_all != token_wo
    token = "HOLD_FILTERS" if cluster_conflict else token_all

    paper_lo = stats_all.get("roi_ci_lo")
    paper_can_overturn = (
        isinstance(paper_lo, (int, float))
        and isinstance(bt_hi, (int, float))
        and float(paper_lo) > 0
        and float(bt_hi) < 0
        and _sign(stats_wo.get("roi_ci_lo"), stats_wo.get("roi_ci_hi")) == "pos"  # type: ignore[arg-type]
    )

    settled_cluster = pd.DataFrame()
    if not settled.empty and not cluster.empty:
        settled = settled.copy()
        settled["bet_id"] = settled["bet_id"].astype(str)
        cluster_ids = set(cluster["bet_id"].astype(str))
        settled_cluster = settled[settled["bet_id"].isin(cluster_ids)]

    pred_meta = _prediction_close_columns(settings.prediction_history_path)
    lock = _git_filter_lock()

    payload = {
        "token": token,
        "cluster_conflict": cluster_conflict,
        "token_all_rows": token_all,
        "token_without_cluster": token_wo,
        "paper_can_overturn_locked_backtest": bool(paper_can_overturn),
        "filters_frozen": LOCKED,
        "filter_lock_git": lock,
        "paper": {
            "all": stats_all,
            "first_97": stats_97,
            "cluster_2026_12_12": stats_cluster,
            "without_cluster": stats_wo,
        },
        "locked_live_filter_backtest": {
            "n": live_bt.get("n_bets"),
            "hit_rate": live_bt.get("win_rate"),
            "roi": live_bt.get("roi_flat"),
            "pnl_units": live_bt.get("profit_units"),
            "roi_ci_lo": live_bt.get("roi_ci_lo"),
            "roi_ci_hi": live_bt.get("roi_ci_hi"),
            "label": live_bt.get("label"),
            "filter": edge.get("current_live_filter"),
            "n_grid_cells": edge.get("n_grid_cells"),
            "n_positive_ci_cells": edge.get("n_positive_ci_cells"),
            "best_positive_ci_cell": edge.get("best_positive_ci_cell"),
            "grid_path": str(grid_path) if grid_path.exists() else None,
        },
        "live_hist_sim_different_band": {
            "n": live_hist.get("n_bets"),
            "roi": live_hist.get("roi"),
            "roi_ci_lo": live_hist.get("roi_ci_lo"),
            "roi_ci_hi": live_hist.get("roi_ci_hi"),
            "filter": live_hist.get("filter"),
            "note": "Different prob/edge band than the locked live filter; not the gate comparator.",
        },
        "cluster_settled_sources": (
            settled_cluster["source"].astype(str).value_counts().to_dict()
            if not settled_cluster.empty and "source" in settled_cluster.columns
            else {}
        ),
        "prediction_history": pred_meta,
        "bootstrap": {"seed": BOOTSTRAP_SEED, "draws": BOOTSTRAP_DRAWS},
    }
    print(json.dumps(payload, sort_keys=True, indent=2, default=str))
    print(f"TOKEN={token}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
