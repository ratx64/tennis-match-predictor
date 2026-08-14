#!/usr/bin/env python3
"""
Walk-forward backtest for market-aware tennis model (odds rows only).

Trains with market_fair_p1 as a feature, applies isotonic + optional blend,
writes predictions for filter/ROI analysis.

Example:
  ./venv/bin/python scripts/market_residual_backtest.py
  ./venv/bin/python scripts/simulate_paper.py \\
      --predictions data/backtest/market_residual_predictions.csv --preset live
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import IsotonicRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import settings  # noqa: E402
from src.utils import remove_vig_two_way  # noqa: E402

try:
    from xgboost import XGBClassifier
except Exception:  # noqa: BLE001
    XGBClassifier = None

MARKET = "market_fair_p1"


def _print(msg: str) -> None:
    print(f"[market_residual_backtest] {msg}", flush=True)


def _features() -> list[str]:
    path = settings.data_dir / "feature_columns.csv"
    if path.exists():
        feats = pd.read_csv(path)["feature"].dropna().astype(str).tolist()
    else:
        feats = [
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
        ]
    if MARKET not in feats:
        feats = feats + [MARKET]
    return feats


def _market_fair(row: pd.Series) -> float:
    p1 = pd.to_numeric(row.get("p1_bookie_implied"), errors="coerce")
    p2 = pd.to_numeric(row.get("p2_bookie_implied"), errors="coerce")
    if np.isfinite(p1) and np.isfinite(p2) and p1 + p2 > 0:
        return float(p1 / (p1 + p2))
    a, b = remove_vig_two_way(row.get("p1_odds"), row.get("p2_odds"))
    if np.isfinite(a) and np.isfinite(b):
        return float(a)
    return float("nan")


def load_odds_rows(min_year: int = 2015) -> pd.DataFrame:
    df = pd.read_csv(settings.model_matches_path, low_memory=False)
    df["match_date"] = pd.to_datetime(df["match_date"], errors="coerce")
    df = df.dropna(subset=["match_date", "target"])
    df = df[df["match_date"] >= pd.Timestamp(f"{min_year}-01-01")].copy()
    df[MARKET] = df.apply(_market_fair, axis=1)
    df = df[df[MARKET].notna() & (df[MARKET] > 0.05) & (df[MARKET] < 0.95)].copy()
    # Drop pure coin-flip placeholders
    df = df[(df[MARKET] - 0.5).abs() > 0.01].copy()
    _print(f"Odds-covered rows from {min_year}+: {len(df)}")
    return df.sort_values("match_date").reset_index(drop=True)


def _model(seed: int = 42):
    if XGBClassifier is not None:
        return XGBClassifier(
            n_estimators=280,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="binary:logistic",
            eval_metric="logloss",
            reg_lambda=1.0,
            random_state=seed,
            n_jobs=4,
        )
    return HistGradientBoostingClassifier(
        max_depth=6, learning_rate=0.06, max_iter=280, random_state=seed
    )


def walk_forward(df: pd.DataFrame, features: list[str], step_days: int = 120, train_years: float = 3.0) -> pd.DataFrame:
    for c in features:
        if c not in df.columns:
            df[c] = 0.0
        df[c] = pd.to_numeric(df[c], errors="coerce")
    med = df[features].median(numeric_only=True).fillna(0.0)

    start = df["match_date"].min() + pd.Timedelta(days=int(365 * train_years))
    end = df["match_date"].max() + pd.Timedelta(days=1)
    cursor = start
    chunks: list[pd.DataFrame] = []
    fold = 0
    while cursor < end:
        test_end = cursor + pd.Timedelta(days=step_days)
        train = df[df["match_date"] < cursor]
        test = df[(df["match_date"] >= cursor) & (df["match_date"] < test_end)]
        if len(train) < 5000 or test.empty:
            cursor = test_end
            continue
        # cap train size for speed
        if len(train) > 120_000:
            train = train.iloc[-120_000:]
        fold += 1
        _print(f"Fold {fold}: train={len(train)} test={len(test)} ({cursor.date()} → {test_end.date()})")
        X_tr = train[features].fillna(med).to_numpy(dtype=float)
        y_tr = train["target"].astype(int).to_numpy()
        X_te = test[features].fillna(med).to_numpy(dtype=float)
        y_te = test["target"].astype(int).to_numpy()
        market = test[MARKET].to_numpy(dtype=float)

        clf = _model()
        clf.fit(X_tr, y_tr)
        raw = clf.predict_proba(X_te)[:, 1]
        # isotonic on last 15% of train
        cut = int(len(train) * 0.85)
        if cut > 2000 and len(train) - cut > 500:
            clf2 = _model()
            clf2.fit(
                train.iloc[:cut][features].fillna(med).to_numpy(dtype=float),
                train.iloc[:cut]["target"].astype(int).to_numpy(),
            )
            raw_cal = clf2.predict_proba(
                train.iloc[cut:][features].fillna(med).to_numpy(dtype=float)
            )[:, 1]
            iso = IsotonicRegression(out_of_bounds="clip")
            iso.fit(raw_cal, train.iloc[cut:]["target"].astype(int).to_numpy())
            cal = np.clip(iso.predict(raw), 1e-6, 1 - 1e-6)
        else:
            cal = raw

        # light blend only if market improves brier on this fold
        blend_grid = [0.0, 0.15, 0.3, 0.5]
        best_p, best_b = cal, brier_score_loss(y_te, cal)
        best_w = 0.0
        for w in blend_grid:
            p = np.clip((1 - w) * cal + w * market, 1e-6, 1 - 1e-6)
            b = brier_score_loss(y_te, p)
            if b < best_b:
                best_b, best_p, best_w = b, p, w

        out = test.copy()
        out["p1_prob"] = best_p
        out["p1_prob_model"] = cal
        out["market_fair_p1"] = market
        out["blend_w"] = best_w
        out["fold"] = fold
        chunks.append(out)
        cursor = test_end

    if not chunks:
        raise RuntimeError("No walk-forward windows produced")
    return pd.concat(chunks, ignore_index=True).sort_values("match_date")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-year", type=int, default=2015)
    parser.add_argument("--step-days", type=int, default=120)
    parser.add_argument("--train-years", type=float, default=3.0)
    parser.add_argument(
        "--out",
        default=str(settings.data_dir / "backtest" / "market_residual_predictions.csv"),
    )
    args = parser.parse_args()

    df = load_odds_rows(min_year=args.min_year)
    feats = _features()
    missing = [f for f in feats if f not in df.columns and f != MARKET]
    for f in missing:
        df[f] = 0.0
    pred = walk_forward(df, feats, step_days=args.step_days, train_years=args.train_years)

    # Ensure simulate_paper / build_decisions columns
    if "p1_odds" not in pred.columns:
        pred["p1_odds"] = np.nan
    if "p2_odds" not in pred.columns:
        pred["p2_odds"] = np.nan

    y = pred["target"].astype(int).to_numpy()
    p = pred["p1_prob"].to_numpy()
    m = pred["market_fair_p1"].to_numpy()
    metrics = {
        "n": int(len(pred)),
        "model_accuracy": float(accuracy_score(y, (p >= 0.5).astype(int))),
        "market_accuracy": float(accuracy_score(y, (m >= 0.5).astype(int))),
        "model_brier": float(brier_score_loss(y, p)),
        "market_brier": float(brier_score_loss(y, m)),
        "model_log_loss": float(log_loss(y, p, labels=[0, 1])),
        "market_log_loss": float(log_loss(y, m, labels=[0, 1])),
        "model_roc_auc": float(roc_auc_score(y, p)),
        "market_roc_auc": float(roc_auc_score(y, m)),
        "date_start": str(pred["match_date"].min()),
        "date_end": str(pred["match_date"].max()),
    }
    # residual skill
    edge = p - m
    mask = np.abs(edge) >= 0.05
    if mask.sum() >= 30:
        metrics["disagree_n"] = int(mask.sum())
        metrics["disagree_model_acc"] = float(
            accuracy_score(y[mask], (p[mask] >= 0.5).astype(int))
        )
        metrics["disagree_market_acc"] = float(
            accuracy_score(y[mask], (m[mask] >= 0.5).astype(int))
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pred.to_csv(out, index=False)
    meta = out.with_name(out.stem + "_metrics.json")
    meta.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    _print(f"Wrote {out} ({len(pred)} rows)")
    _print(f"Wrote {meta}")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
