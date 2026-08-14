#!/usr/bin/env python3
"""
Historical paper-trade simulation for moneyball tennis.

Replays walk-forward backtest predictions (past matches with known results + odds)
through bet filters and writes:
  - bet-by-bet ledger CSV
  - equity curve CSV
  - summary JSON

Examples:
  ./venv/bin/python scripts/simulate_paper.py --from 2024-01-01 --to 2026-08-01
  ./venv/bin/python scripts/simulate_paper.py --preset live
  ./venv/bin/python scripts/simulate_paper.py --prob-min 0.70 --prob-max 0.80 \\
      --edge-min 0.00 --odds-min 2.5 --odds-max 3.5 --label longshot_probe
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import settings  # noqa: E402


def _load_build_decisions():
    import importlib.util

    mod_path = ROOT / "src" / "06_backtest.py"
    spec = importlib.util.spec_from_file_location("moneyball_backtest_mod", mod_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_decisions


def _print(msg: str) -> None:
    print(f"[simulate_paper] {msg}")


def _bootstrap_roi(pnl: np.ndarray, n_boot: int = 500, seed: int = 42) -> tuple[float, float]:
    if len(pnl) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = [float(rng.choice(pnl, size=len(pnl), replace=True).mean()) for _ in range(n_boot)]
    lo, hi = np.percentile(means, [5, 95])
    return float(lo), float(hi)


def load_decisions(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Generate with: python src/06_backtest.py"
        )
    raw = pd.read_csv(path, low_memory=False)
    build_decisions = _load_build_decisions()
    d = build_decisions(raw)
    d["match_date"] = pd.to_datetime(d.get("match_date"), errors="coerce")
    if "surface" not in d.columns:
        d["surface"] = "Hard"
    d["p1"] = raw.get("p1", pd.Series(index=d.index, dtype=object))
    d["p2"] = raw.get("p2", pd.Series(index=d.index, dtype=object))
    d["match_id"] = raw.get("match_id", pd.Series(range(len(d))))
    d = d.dropna(subset=["match_date", "our_prob", "bookie_implied", "chosen_odds", "won"])
    d["is_favorite"] = d["bookie_implied"] >= 0.5
    return d.sort_values("match_date").reset_index(drop=True)


def apply_date_filter(d: pd.DataFrame, date_from: str | None, date_to: str | None) -> pd.DataFrame:
    out = d
    if date_from:
        out = out[out["match_date"] >= pd.Timestamp(date_from)]
    if date_to:
        # inclusive end day
        out = out[out["match_date"] < pd.Timestamp(date_to) + pd.Timedelta(days=1)]
    return out.reset_index(drop=True)


def apply_filter(
    d: pd.DataFrame,
    *,
    prob_min: float,
    prob_max: float,
    edge_min: float,
    odds_min: float,
    odds_max: float,
    favorites_only: bool = False,
    dogs_only: bool = False,
    surfaces: list[str] | None = None,
) -> pd.DataFrame:
    m = (
        (d["our_prob"] >= prob_min)
        & (d["our_prob"] <= prob_max)
        & (d["edge"] >= edge_min)
        & (d["chosen_odds"] >= odds_min)
        & (d["chosen_odds"] <= odds_max)
        & (d["chosen_odds"] > 1.0)
    )
    if favorites_only:
        m &= d["is_favorite"]
    if dogs_only:
        m &= ~d["is_favorite"]
    if surfaces:
        allowed = {s.strip().lower() for s in surfaces if s.strip()}
        m &= d["surface"].astype(str).str.lower().isin(allowed)
    return d.loc[m].copy()


def build_ledger(bets: pd.DataFrame, unit: float = 1.0) -> pd.DataFrame:
    if bets.empty:
        return pd.DataFrame(
            columns=[
                "match_date",
                "match_id",
                "surface",
                "p1",
                "p2",
                "pick_side",
                "our_prob",
                "bookie_implied",
                "edge",
                "odds",
                "won",
                "stake_units",
                "pnl_units",
                "equity_units",
            ]
        )
    rows = bets.copy()
    rows["stake_units"] = float(unit)
    rows["pnl_units"] = np.where(
        rows["won"].astype(bool),
        rows["stake_units"] * (rows["chosen_odds"] - 1.0),
        -rows["stake_units"],
    )
    rows["equity_units"] = rows["pnl_units"].cumsum()
    out = pd.DataFrame(
        {
            "match_date": rows["match_date"].dt.strftime("%Y-%m-%d"),
            "match_id": rows.get("match_id"),
            "surface": rows.get("surface"),
            "p1": rows.get("p1"),
            "p2": rows.get("p2"),
            "pick_side": rows.get("pick_side"),
            "our_prob": rows["our_prob"].round(4),
            "bookie_implied": rows["bookie_implied"].round(4),
            "edge": rows["edge"].round(4),
            "odds": rows["chosen_odds"].round(3),
            "is_favorite": rows["is_favorite"],
            "won": rows["won"].astype(bool),
            "stake_units": rows["stake_units"],
            "pnl_units": rows["pnl_units"].round(4),
            "equity_units": rows["equity_units"].round(4),
        }
    )
    return out


def summarize(ledger: pd.DataFrame) -> dict:
    if ledger.empty:
        return {
            "n_bets": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": None,
            "units_staked": 0.0,
            "units_pnl": 0.0,
            "roi": None,
            "avg_odds": None,
            "avg_edge": None,
            "max_drawdown_units": 0.0,
            "roi_ci_lo": None,
            "roi_ci_hi": None,
            "final_equity": 0.0,
        }
    pnl = ledger["pnl_units"].to_numpy(dtype=float)
    wins = int(ledger["won"].sum())
    n = len(ledger)
    equity = ledger["equity_units"]
    peak = equity.cummax()
    dd = float((equity - peak).min())
    lo, hi = _bootstrap_roi(pnl)
    staked = float(ledger["stake_units"].sum())
    total_pnl = float(pnl.sum())
    return {
        "n_bets": n,
        "wins": wins,
        "losses": n - wins,
        "win_rate": round(wins / n, 4),
        "units_staked": round(staked, 2),
        "units_pnl": round(total_pnl, 2),
        "roi": round(total_pnl / staked, 4) if staked else None,
        "avg_odds": round(float(ledger["odds"].mean()), 3),
        "avg_edge": round(float(ledger["edge"].mean()), 4),
        "max_drawdown_units": round(dd, 2),
        "roi_ci_lo": round(lo, 4),
        "roi_ci_hi": round(hi, 4),
        "final_equity": round(float(equity.iloc[-1]), 2),
        "first_bet": str(ledger["match_date"].iloc[0]),
        "last_bet": str(ledger["match_date"].iloc[-1]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictions",
        default=str(settings.data_dir / "backtest" / "backtest_predictions.csv"),
    )
    parser.add_argument("--from", dest="date_from", default=None, help="YYYY-MM-DD inclusive")
    parser.add_argument("--to", dest="date_to", default=None, help="YYYY-MM-DD inclusive")
    parser.add_argument("--preset", choices=["live", "custom"], default="custom")
    parser.add_argument("--prob-min", type=float, default=None)
    parser.add_argument("--prob-max", type=float, default=None)
    parser.add_argument("--edge-min", type=float, default=None)
    parser.add_argument("--odds-min", type=float, default=None)
    parser.add_argument("--odds-max", type=float, default=None)
    parser.add_argument("--favorites-only", action="store_true")
    parser.add_argument("--dogs-only", action="store_true")
    parser.add_argument("--surface", action="append", default=None, help="Repeatable: Hard/Clay/Grass")
    parser.add_argument("--unit", type=float, default=1.0)
    parser.add_argument("--label", default="sim")
    parser.add_argument(
        "--out-dir",
        default=str(settings.data_dir / "backtest" / "paper_sims"),
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    if args.preset == "live" or all(
        v is None
        for v in (args.prob_min, args.prob_max, args.edge_min, args.odds_min, args.odds_max)
    ):
        # Default to current live filter when no overrides.
        filt = {
            "prob_min": float(settings.min_value_prob if args.prob_min is None else args.prob_min),
            "prob_max": float(settings.max_value_prob if args.prob_max is None else args.prob_max),
            "edge_min": float(settings.min_edge if args.edge_min is None else args.edge_min),
            "odds_min": float(settings.min_bet_odds if args.odds_min is None else args.odds_min),
            "odds_max": float(settings.max_bet_odds if args.odds_max is None else args.odds_max),
        }
        if args.preset != "live" and args.label == "sim":
            args.label = "live_filter"
    else:
        filt = {
            "prob_min": float(args.prob_min if args.prob_min is not None else settings.min_value_prob),
            "prob_max": float(args.prob_max if args.prob_max is not None else settings.max_value_prob),
            "edge_min": float(args.edge_min if args.edge_min is not None else settings.min_edge),
            "odds_min": float(args.odds_min if args.odds_min is not None else settings.min_bet_odds),
            "odds_max": float(args.odds_max if args.odds_max is not None else settings.max_bet_odds),
        }

    _print(f"Loading decisions from {args.predictions}")
    d = load_decisions(Path(args.predictions))
    d = apply_date_filter(d, args.date_from, args.date_to)
    _print(f"Rows in window: {len(d)} ({args.date_from or '…'} → {args.date_to or '…'})")

    bets = apply_filter(
        d,
        favorites_only=args.favorites_only,
        dogs_only=args.dogs_only,
        surfaces=args.surface,
        **filt,
    )
    _print(f"Bets after filter: {len(bets)}")
    ledger = build_ledger(bets, unit=args.unit)
    summary = summarize(ledger)
    summary["filter"] = filt
    summary["label"] = args.label
    summary["date_from"] = args.date_from
    summary["date_to"] = args.date_to
    summary["favorites_only"] = args.favorites_only
    summary["dogs_only"] = args.dogs_only
    summary["surfaces"] = args.surface
    summary["unit"] = args.unit
    summary["odds_source"] = "historical_book_odds_in_backtest"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in args.label)
    ledger_path = out_dir / f"{safe}_ledger.csv"
    equity_path = out_dir / f"{safe}_equity.csv"
    summary_path = out_dir / f"{safe}_summary.json"

    ledger.to_csv(ledger_path, index=False)
    if not ledger.empty:
        ledger[["match_date", "equity_units", "pnl_units"]].to_csv(equity_path, index=False)
    else:
        pd.DataFrame(columns=["match_date", "equity_units", "pnl_units"]).to_csv(equity_path, index=False)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    _print(f"Ledger  -> {ledger_path}")
    _print(f"Equity  -> {equity_path}")
    _print(f"Summary -> {summary_path}")

    print("\n=== Historical paper sim ===")
    print(f"label: {args.label}")
    print(f"filter: {filt}")
    print(
        f"n={summary['n_bets']} wr={summary['win_rate']} "
        f"pnl={summary['units_pnl']}u roi={summary['roi']} "
        f"ci=[{summary['roi_ci_lo']}, {summary['roi_ci_hi']}] "
        f"maxDD={summary['max_drawdown_units']}u"
    )
    if summary["n_bets"]:
        print(f"span: {summary.get('first_bet')} → {summary.get('last_bet')}")
    if summary["roi"] is not None and summary["roi_ci_hi"] is not None and summary["roi_ci_hi"] < 0:
        print("NOTE: 90% CI entirely below 0 — filter loses on this historical window.")
    if summary["n_bets"] < 100:
        print("NOTE: sample < 100 — treat ROI as provisional.")

    if args.json:
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
