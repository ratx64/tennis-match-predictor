#!/usr/bin/env python3
"""
Tennis filter + calibration report.

Uses walk-forward backtest predictions to:
  1) Calibration table (predicted conf vs empirical win rate)
  2) Expanded ROI grid (prob × edge × odds band)
  3) Segment ROI (surface, favorite/dog)
  4) Optional isotonic recalibration and re-score of the grid

Primary sort key: flat unit ROI, then n_bets, then bootstrap lower CI.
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
from src.utils import remove_vig_two_way  # noqa: E402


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
    print(f"[filter_edge_report] {msg}")


def _load_decisions(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run: python src/06_backtest.py  (generates backtest_predictions.csv)"
        )
    raw = pd.read_csv(path, low_memory=False)
    if "p1_prob" not in raw.columns:
        raise ValueError("backtest_predictions.csv missing p1_prob")
    # build_decisions expects odds columns
    for col in ("p1_odds", "p2_odds", "target"):
        if col not in raw.columns:
            raise ValueError(f"backtest_predictions.csv missing {col}")
    build_decisions = _load_build_decisions()
    d = build_decisions(raw)
    d["match_date"] = pd.to_datetime(d.get("match_date"), errors="coerce")
    if "surface" not in d.columns:
        d["surface"] = "Hard"
    d["is_favorite"] = d["bookie_implied"] >= 0.5
    d["odds_band"] = pd.cut(
        d["chosen_odds"],
        bins=[1.0, 1.40, 1.80, 2.50, 3.50, 100.0],
        labels=["1.0-1.4", "1.4-1.8", "1.8-2.5", "2.5-3.5", "3.5+"],
        include_lowest=True,
    )
    return d.dropna(subset=["our_prob", "bookie_implied", "chosen_odds", "won"])


def calibration_table(d: pd.DataFrame, n_bins: int = 10) -> pd.DataFrame:
    """Binned calibration: predicted confidence vs empirical win rate."""
    x = d.copy()
    x["conf"] = x["our_prob"].clip(0.5, 0.999)
    # bins on confidence of picked side
    try:
        x["bin"] = pd.qcut(x["conf"], q=n_bins, duplicates="drop")
    except ValueError:
        x["bin"] = pd.cut(x["conf"], bins=n_bins)
    rows = []
    for b, g in x.groupby("bin", observed=True):
        n = len(g)
        if n == 0:
            continue
        pred = float(g["conf"].mean())
        emp = float(g["won"].mean())
        rows.append(
            {
                "bin": str(b),
                "n": n,
                "avg_pred_conf": round(pred, 4),
                "empirical_wr": round(emp, 4),
                "gap_pred_minus_emp": round(pred - emp, 4),
                "avg_odds": round(float(g["chosen_odds"].mean()), 3),
                "unit_roi": round(float(g["pnl_unit"].mean()), 4),
            }
        )
    return pd.DataFrame(rows)


def fit_isotonic(d: pd.DataFrame) -> pd.Series:
    """Out-of-time style: fit isotonic on first 70% by date, apply to all."""
    from sklearn.isotonic import IsotonicRegression

    x = d.sort_values("match_date").reset_index(drop=True)
    split = max(100, int(len(x) * 0.7))
    train = x.iloc[:split]
    iso = IsotonicRegression(out_of_bounds="clip")
    # Calibrate P(pick wins) from our_prob
    iso.fit(train["our_prob"].to_numpy(), train["won"].astype(int).to_numpy())
    calibrated = iso.predict(x["our_prob"].to_numpy())
    out = x.copy()
    out["our_prob_raw"] = out["our_prob"]
    out["our_prob"] = np.clip(calibrated, 0.001, 0.999)
    out["edge"] = out["our_prob"] - out["bookie_implied"]
    out["expected_value"] = out["our_prob"] * out["chosen_odds"] - 1.0
    # pnl_unit unchanged (actual outcomes)
    return out


def bootstrap_roi_ci(pnl: np.ndarray, n_boot: int = 400, seed: int = 42) -> tuple[float, float]:
    if len(pnl) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = []
    n = len(pnl)
    for _ in range(n_boot):
        sample = rng.choice(pnl, size=n, replace=True)
        means.append(float(sample.mean()))
    lo, hi = np.percentile(means, [5, 95])
    return float(lo), float(hi)


def summarize_slice(bets: pd.DataFrame, label: str = "") -> dict:
    if bets.empty:
        return {
            "label": label,
            "n_bets": 0,
            "win_rate": float("nan"),
            "avg_odds": float("nan"),
            "avg_edge": float("nan"),
            "avg_pred": float("nan"),
            "roi_flat": 0.0,
            "profit_units": 0.0,
            "roi_ci_lo": float("nan"),
            "roi_ci_hi": float("nan"),
            "max_dd": 0.0,
        }
    pnl = bets["pnl_unit"].to_numpy(dtype=float)
    curve = bets["pnl_unit"].cumsum()
    peak = curve.cummax()
    dd = float(((curve - peak)).min()) if len(curve) else 0.0
    lo, hi = bootstrap_roi_ci(pnl)
    return {
        "label": label,
        "n_bets": int(len(bets)),
        "win_rate": round(float(bets["won"].mean()), 4),
        "avg_odds": round(float(bets["chosen_odds"].mean()), 3),
        "avg_edge": round(float(bets["edge"].mean()), 4),
        "avg_pred": round(float(bets["our_prob"].mean()), 4),
        "roi_flat": round(float(pnl.mean()), 4),
        "profit_units": round(float(pnl.sum()), 2),
        "roi_ci_lo": round(lo, 4),
        "roi_ci_hi": round(hi, 4),
        "max_dd": round(dd, 2),
    }


def filter_bets(
    d: pd.DataFrame,
    *,
    prob_min: float,
    prob_max: float,
    edge_min: float,
    odds_min: float,
    odds_max: float,
) -> pd.DataFrame:
    m = (
        (d["our_prob"] >= prob_min)
        & (d["our_prob"] <= prob_max)
        & (d["edge"] >= edge_min)
        & (d["chosen_odds"] >= odds_min)
        & (d["chosen_odds"] <= odds_max)
        & np.isfinite(d["chosen_odds"])
        & (d["chosen_odds"] > 1.0)
    )
    return d.loc[m].copy()


def roi_grid(d: pd.DataFrame) -> pd.DataFrame:
    prob_mins = [0.55, 0.60, 0.65, 0.70]
    edge_mins = [0.00, 0.02, 0.04, 0.06, 0.08, 0.10]
    odds_bands = [
        (1.30, 1.80),
        (1.40, 2.50),
        (1.80, 2.50),
        (1.40, 3.50),
        (2.50, 3.50),
    ]
    rows = []
    for pmin in prob_mins:
        for pmax in (0.70, 0.75, 0.80, 0.99):
            if pmax <= pmin:
                continue
            for emin in edge_mins:
                for omin, omax in odds_bands:
                    bets = filter_bets(
                        d,
                        prob_min=pmin,
                        prob_max=pmax,
                        edge_min=emin,
                        odds_min=omin,
                        odds_max=omax,
                    )
                    if len(bets) < 30:
                        continue
                    s = summarize_slice(
                        bets,
                        label=f"p[{pmin:.2f}-{pmax:.2f}] e>={emin:.2f} o[{omin:.2f}-{omax:.2f}]",
                    )
                    s.update(
                        {
                            "prob_min": pmin,
                            "prob_max": pmax,
                            "edge_min": emin,
                            "odds_min": omin,
                            "odds_max": omax,
                        }
                    )
                    rows.append(s)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(
        ["roi_flat", "n_bets", "roi_ci_lo"], ascending=[False, False, False]
    ).reset_index(drop=True)


def segment_roi(d: pd.DataFrame, live_like: dict) -> pd.DataFrame:
    """Segment under a candidate live filter."""
    base = filter_bets(d, **live_like)
    rows = [summarize_slice(base, "ALL")]
    for surf, g in base.groupby(base["surface"].fillna("Hard")):
        rows.append(summarize_slice(g, f"surface={surf}"))
    for name, mask in (
        ("favorite", base["is_favorite"] == True),  # noqa: E712
        ("dog", base["is_favorite"] == False),  # noqa: E712
    ):
        rows.append(summarize_slice(base.loc[mask], name))
    for band, g in base.groupby("odds_band", observed=True):
        rows.append(summarize_slice(g, f"odds={band}"))
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictions",
        default=str(settings.data_dir / "backtest" / "backtest_predictions.csv"),
    )
    parser.add_argument(
        "--out-dir",
        default=str(settings.data_dir / "backtest" / "filter_edge"),
    )
    parser.add_argument("--calibrate", action="store_true", help="Also run isotonic recalibration path")
    parser.add_argument("--json-summary", action="store_true")
    parser.add_argument("--top", type=int, default=15)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    _print(f"Loading {args.predictions}")
    d = _load_decisions(Path(args.predictions))
    _print(f"Decision rows: {len(d)}")

    cal = calibration_table(d)
    cal_path = out_dir / "calibration.csv"
    cal.to_csv(cal_path, index=False)
    _print(f"Wrote {cal_path}")

    grid = roi_grid(d)
    grid_path = out_dir / "roi_grid.csv"
    grid.to_csv(grid_path, index=False)
    _print(f"Wrote {grid_path} ({len(grid)} cells with n>=30)")

    # Live-like filter (current config)
    live_like = {
        "prob_min": float(settings.min_value_prob),
        "prob_max": float(settings.max_value_prob),
        "edge_min": float(settings.min_edge),
        "odds_min": float(settings.min_bet_odds),
        "odds_max": float(settings.max_bet_odds),
    }
    live_bets = filter_bets(d, **live_like)
    live_sum = summarize_slice(live_bets, "current_live_filter")
    segs = segment_roi(d, live_like)
    segs_path = out_dir / "segments_live_filter.csv"
    segs.to_csv(segs_path, index=False)

    positive = grid[grid["roi_ci_lo"] > 0] if not grid.empty else grid
    best = grid.head(1).to_dict(orient="records")[0] if len(grid) else None
    best_positive = (
        positive.head(1).to_dict(orient="records")[0] if len(positive) else None
    )

    summary = {
        "n_decision_rows": int(len(d)),
        "calibration_path": str(cal_path),
        "roi_grid_path": str(grid_path),
        "segments_path": str(segs_path),
        "current_live_filter": live_like,
        "current_live_summary": live_sum,
        "best_grid_cell": best,
        "best_positive_ci_cell": best_positive,
        "n_grid_cells": int(len(grid)),
        "n_positive_ci_cells": int(len(positive)) if not positive.empty else 0,
        "calibration_overconfidence": (
            round(float(cal["gap_pred_minus_emp"].mean()), 4) if not cal.empty else None
        ),
    }

    if args.calibrate:
        _print("Fitting isotonic calibration on first 70% by date…")
        d_cal = fit_isotonic(d)
        grid_cal = roi_grid(d_cal)
        grid_cal_path = out_dir / "roi_grid_calibrated.csv"
        grid_cal.to_csv(grid_cal_path, index=False)
        cal2 = calibration_table(d_cal)
        cal2.to_csv(out_dir / "calibration_after_isotonic.csv", index=False)
        live_cal = summarize_slice(filter_bets(d_cal, **live_like), "live_filter_calibrated")
        summary["calibrated"] = {
            "roi_grid_path": str(grid_cal_path),
            "best_grid_cell": (
                grid_cal.head(1).to_dict(orient="records")[0] if len(grid_cal) else None
            ),
            "n_positive_ci_cells": int((grid_cal["roi_ci_lo"] > 0).sum()) if len(grid_cal) else 0,
            "current_live_summary": live_cal,
            "calibration_overconfidence": (
                round(float(cal2["gap_pred_minus_emp"].mean()), 4) if not cal2.empty else None
            ),
        }
        _print(f"Wrote calibrated grid -> {grid_cal_path}")

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _print(f"Wrote {summary_path}")

    # Console
    print("\n=== Calibration (pred conf vs empirical WR) ===")
    if not cal.empty:
        print(cal.to_string(index=False))
        print(f"Mean overconfidence (pred-emp): {summary['calibration_overconfidence']}")

    print("\n=== Current live filter ===")
    print(live_like)
    print(live_sum)

    print(f"\n=== Top {args.top} grid cells by ROI ===")
    if grid.empty:
        print("(no cells with n>=30)")
    else:
        cols = [
            "label",
            "n_bets",
            "win_rate",
            "roi_flat",
            "roi_ci_lo",
            "roi_ci_hi",
            "profit_units",
            "avg_odds",
        ]
        print(grid[cols].head(args.top).to_string(index=False))
        print(f"\nCells with 90% CI entirely > 0: {summary['n_positive_ci_cells']}")
        if best_positive:
            print("Best +CI cell:", best_positive.get("label"), best_positive)
        elif best:
            print("Best ROI cell (CI may cross 0):", best.get("label"), f"roi={best.get('roi_flat')}")

    print("\n=== Segments under current live filter ===")
    print(segs.to_string(index=False))

    if args.json_summary:
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
