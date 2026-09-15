#!/usr/bin/env python3
"""Moneyball tennis live accuracy + paper unit-P&L report."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import settings  # noqa: E402


def _load(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    hist = _load(settings.prediction_history_path)
    open_bets = _load(settings.open_bets_path)
    settled = _load(settings.settled_bets_path)
    bankroll = _load(settings.bankroll_path)
    paper = _load(settings.paper_ledger_path)
    summary = _load(settings.data_dir / "bankroll_summary.csv")
    metrics = {}
    if settings.metrics_path.exists():
        try:
            metrics = json.loads(settings.metrics_path.read_text(encoding="utf-8"))
        except Exception:
            metrics = {}

    # Prediction accuracy (resolved history)
    resolved = hist[hist["result"].fillna("pending").astype(str).str.lower().ne("pending")].copy()
    if "predicted_correct" in resolved.columns and resolved["predicted_correct"].notna().any():
        correct = resolved["predicted_correct"]
        # CSV may store bools as strings ("True"/"False"/"1"/"0").
        if correct.dtype == object or str(correct.dtype).startswith("string"):
            normalized = (
                correct.astype(str)
                .str.strip()
                .str.lower()
                .map({"true": 1, "false": 0, "1": 1, "0": 0, "yes": 1, "no": 0})
            )
            numeric = pd.to_numeric(normalized, errors="coerce")
        else:
            numeric = pd.to_numeric(correct, errors="coerce")
        pred_n = int(numeric.notna().sum())
        pred_acc = float(numeric.mean()) if pred_n else None
    elif not resolved.empty and "winner" in resolved.columns:
        mask = resolved["winner"].notna() & resolved["predicted_winner"].notna()
        pred_n = int(mask.sum())
        pred_acc = (
            float(
                (
                    resolved.loc[mask, "winner"].astype(str).str.lower().str.strip()
                    == resolved.loc[mask, "predicted_winner"].astype(str).str.lower().str.strip()
                ).mean()
            )
            if pred_n
            else None
        )
    else:
        pred_n, pred_acc = 0, None

    # Kelly bankroll
    settled_ledger = bankroll[bankroll["result"].isin(["win", "loss", "push"])].copy() if not bankroll.empty else pd.DataFrame()
    if not settled_ledger.empty:
        staked = float(pd.to_numeric(settled_ledger["stake"], errors="coerce").fillna(0).sum())
        pnl = float(pd.to_numeric(settled_ledger["pnl"], errors="coerce").fillna(0).sum())
        wr = float(settled_ledger["result"].eq("win").mean())
        kelly = {
            "n": int(len(settled_ledger)),
            "win_rate": round(wr, 4),
            "staked": round(staked, 2),
            "pnl": round(pnl, 2),
            "roi": round(pnl / staked, 4) if staked else 0.0,
            "balance": float(pd.to_numeric(bankroll["balance"], errors="coerce").dropna().iloc[-1])
            if "balance" in bankroll.columns and not bankroll.empty
            else None,
        }
    else:
        kelly = {"n": 0, "win_rate": None, "staked": 0, "pnl": 0, "roi": None, "balance": None}

    # Paper unit ledger
    if not paper.empty and "paper_pnl_units" in paper.columns:
        p_staked = float(pd.to_numeric(paper["paper_stake_units"], errors="coerce").fillna(1).sum())
        p_pnl = float(pd.to_numeric(paper["paper_pnl_units"], errors="coerce").fillna(0).sum())
        p_wr = float(paper["result"].eq("win").mean()) if "result" in paper.columns else None
        paper_summary = {
            "n": int(len(paper)),
            "win_rate": round(p_wr, 4) if p_wr is not None else None,
            "units_staked": round(p_staked, 2),
            "units_pnl": round(p_pnl, 2),
            "roi": round(p_pnl / p_staked, 4) if p_staked else 0.0,
        }
    else:
        paper_summary = {"n": 0, "win_rate": None, "units_staked": 0, "units_pnl": 0, "roi": None}

    open_n = int((open_bets.get("status", pd.Series(dtype=str)).astype(str).str.lower().eq("open")).sum()) if not open_bets.empty else 0
    if open_bets.empty:
        open_n = 0
    elif "status" not in open_bets.columns:
        open_n = len(open_bets)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "offline_train_metrics": metrics,
        "prediction_history": {
            "total": int(len(hist)),
            "resolved": pred_n,
            "accuracy": round(pred_acc, 4) if pred_acc is not None else None,
            "pending": int(len(hist) - pred_n) if len(hist) else 0,
        },
        "open_bets_remaining": open_n,
        "settled_bets_file_rows": int(len(settled)),
        "kelly_bankroll": kelly,
        "paper_unit_ledger": paper_summary,
        "filters_live": {
            "min_value_prob": settings.min_value_prob,
            "max_value_prob": settings.max_value_prob,
            "min_edge": settings.min_edge,
            "min_bet_odds": settings.min_bet_odds,
            "max_bet_odds": settings.max_bet_odds,
            "enable_parlays": settings.enable_parlays,
            "kelly_fraction": settings.kelly_fraction,
        },
        "notes": [
            "Paper unit ledger is the primary ROI signal (flat 1u, singles only).",
            "Kelly bankroll uses variable stakes and is secondary.",
            "Backtest previously showed negative ROI on looser filters; live filters are tightened.",
            "Target: 100+ paper settled singles before judging edge.",
        ],
    }

    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    print("Moneyball Tennis Accuracy + Paper P&L Report")
    print("=" * 72)
    print(f"Generated: {report['generated_at_utc']}")
    print("\n-- Offline train --")
    if metrics:
        for k, v in metrics.items():
            print(f"  {k}: {v}")
    else:
        print("  (no metrics file)")
    print("\n-- Prediction history --")
    ph = report["prediction_history"]
    print(f"  total={ph['total']}  resolved={ph['resolved']}  acc={ph['accuracy']}  pending={ph['pending']}")
    print("\n-- Open / settled --")
    print(f"  open_remaining={open_n}  settled_file_rows={len(settled)}")
    print("\n-- Kelly bankroll (variable stake) --")
    print(
        f"  n={kelly['n']}  wr={kelly['win_rate']}  pnl={kelly['pnl']}  "
        f"roi={kelly['roi']}  balance={kelly['balance']}"
    )
    print("\n-- Paper unit ledger (flat 1u singles) --")
    print(
        f"  n={paper_summary['n']}  wr={paper_summary['win_rate']}  "
        f"pnl={paper_summary['units_pnl']}u  roi={paper_summary['roi']}  "
        f"staked={paper_summary['units_staked']}u"
    )
    print("\n-- Live bet filters --")
    for k, v in report["filters_live"].items():
        print(f"  {k}: {v}")
    print("\nNotes:")
    for n in report["notes"]:
        print(f"  - {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
