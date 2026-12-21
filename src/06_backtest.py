from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Iterable

# Keep CPU/thread usage predictable across environments.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from config import settings
from src.utils import remove_vig_two_way, save_json

try:
    from xgboost import XGBClassifier
except Exception:  # noqa: BLE001
    XGBClassifier = None


DEFAULT_FEATURES = [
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


def _print(msg: str) -> None:
    print(f"[06_backtest] {msg}")


def _parse_float_grid(text: str) -> list[float]:
    values: list[float] = []
    for token in text.split(","):
        t = token.strip()
        if not t:
            continue
        values.append(float(t))
    if not values:
        raise ValueError(f"Invalid grid specification: {text}")
    return values


def _load_features() -> list[str]:
    feature_path = settings.data_dir / "feature_columns.csv"
    if feature_path.exists():
        spec = pd.read_csv(feature_path)
        values = spec.get("feature", pd.Series(dtype=str)).dropna().astype(str).tolist()
        if values:
            return values
    return DEFAULT_FEATURES


def _to_num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _ensure_odds(df: pd.DataFrame, master_path: Path) -> pd.DataFrame:
    needed = {"p1_odds", "p2_odds", "p1_bookie_implied", "p2_bookie_implied"}
    if needed.issubset(set(df.columns)):
        p1 = pd.to_numeric(df["p1_odds"], errors="coerce")
        if p1.notna().any():
            return df
        # Column exists but is all-NaN (02_features dropped best_odds_* via
        # _MASTER_KEEP_COLS). Fall through and re-merge from master_matches.

    if not master_path.exists() or "match_id" not in df.columns:
        return df

    master = pd.read_csv(master_path, low_memory=False)
    odds_cols = ["best_odds_w", "best_odds_l", "fair_prob_w", "fair_prob_l"]
    if "match_id" not in master.columns:
        master = master.copy()
        master["match_id"] = np.arange(len(master))

    present_cols = [c for c in odds_cols if c in master.columns]
    if not present_cols:
        return df

    merge_cols = ["match_id"] + present_cols
    merged = df.merge(master[merge_cols], on="match_id", how="left")

    if "target" in merged.columns:
        merged["p1_odds"] = np.where(merged["target"].astype(int) == 1, merged.get("best_odds_w"), merged.get("best_odds_l"))
        merged["p2_odds"] = np.where(merged["target"].astype(int) == 1, merged.get("best_odds_l"), merged.get("best_odds_w"))
        merged["p1_bookie_implied"] = np.where(merged["target"].astype(int) == 1, merged.get("fair_prob_w"), merged.get("fair_prob_l"))
        merged["p2_bookie_implied"] = np.where(merged["target"].astype(int) == 1, merged.get("fair_prob_l"), merged.get("fair_prob_w"))

    return merged


def load_model_table(path: Path, master_path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Model table not found: {path}. Run src/02_features.py first.")

    df = pd.read_csv(path, low_memory=False)
    if "match_date" not in df.columns or "target" not in df.columns:
        raise ValueError("model_matches.csv must contain match_date and target columns")

    df["match_date"] = pd.to_datetime(df["match_date"], errors="coerce")
    df = df.dropna(subset=["match_date", "target"]).copy()
    df = _ensure_odds(df, master_path)

    for col in ["p1_odds", "p2_odds", "p1_bookie_implied", "p2_bookie_implied"]:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = _to_num(df[col])

    # Train persists market_fair_p1 only in-memory / feature list; the CSV from
    # 02_features may omit it. Derive the same prior backtest expects.
    from src.train_market import ensure_market_features

    df = ensure_market_features(df)

    return df.sort_values("match_date").reset_index(drop=True)


def _build_model(
    random_state: int = 42,
    model_type: str = "histgb",
    calibrate: bool = False,
):
    use_xgb = model_type == "xgb" and XGBClassifier is not None

    if use_xgb:
        base = XGBClassifier(
            n_estimators=220,
            max_depth=5,
            learning_rate=0.06,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="binary:logistic",
            eval_metric="logloss",
            reg_lambda=1.0,
            random_state=random_state,
            n_jobs=4,
        )
    else:
        base = HistGradientBoostingClassifier(
            max_depth=7,
            learning_rate=0.05,
            max_iter=260,
            random_state=random_state,
        )

    if calibrate:
        return CalibratedClassifierCV(base, method="sigmoid", cv=3)
    return base


def _prepare_matrix(train: pd.DataFrame, test: pd.DataFrame, features: list[str]) -> tuple[np.ndarray, np.ndarray]:
    X_train = train[features].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    X_test = test[features].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    medians = X_train.median(numeric_only=True).fillna(0.0)
    X_train = X_train.fillna(medians)
    X_test = X_test.fillna(medians)
    return X_train.to_numpy(dtype=float), X_test.to_numpy(dtype=float)


def _predict_prob(model, X: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    scores = model.decision_function(X)
    return 1.0 / (1.0 + np.exp(-scores))


def walk_forward_predict(
    df: pd.DataFrame,
    features: list[str],
    step_days: int,
    train_min_days: int,
    min_train_rows: int,
    random_state: int,
    model_type: str,
    calibrate: bool,
    max_train_rows: int | None,
    max_windows: int | None,
) -> pd.DataFrame:
    missing = [f for f in features if f not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns in model table: {missing}")

    start_date = df["match_date"].min() + pd.Timedelta(days=train_min_days)
    end_date = df["match_date"].max() + pd.Timedelta(days=1)

    boundaries: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    cursor = start_date
    while cursor < end_date:
        test_end = cursor + pd.Timedelta(days=step_days)
        boundaries.append((cursor, test_end))
        cursor = test_end

    if max_windows and len(boundaries) > max_windows:
        boundaries = boundaries[-max_windows:]

    windows: list[pd.DataFrame] = []
    for idx, (window_start, window_end) in enumerate(boundaries, start=1):
        train = df[df["match_date"] < window_start].copy()
        test = df[(df["match_date"] >= window_start) & (df["match_date"] < window_end)].copy()

        if max_train_rows and len(train) > max_train_rows:
            train = train.iloc[-max_train_rows:].copy()

        if len(train) < min_train_rows or test.empty:
            continue

        _print(
            f"Window {idx}/{len(boundaries)} | "
            f"{window_start.date()} to {window_end.date()} | "
            f"train={len(train)} test={len(test)}"
        )

        X_train, X_test = _prepare_matrix(train, test, features)
        y_train = train["target"].astype(int).to_numpy()

        model = _build_model(random_state=random_state, model_type=model_type, calibrate=calibrate)
        model.fit(X_train, y_train)

        out = test.copy()
        out["p1_prob"] = _predict_prob(model, X_test)
        windows.append(out)

    if windows:
        return pd.concat(windows, ignore_index=True).sort_values("match_date").reset_index(drop=True)

    # Fallback to single split if walk-forward windows are too small.
    pivot = int(len(df) * 0.8)
    train = df.iloc[:pivot].copy()
    test = df.iloc[pivot:].copy()
    if train.empty or test.empty:
        raise ValueError("Not enough rows for walk-forward or holdout backtest")

    if max_train_rows and len(train) > max_train_rows:
        train = train.iloc[-max_train_rows:].copy()

    X_train, X_test = _prepare_matrix(train, test, features)
    y_train = train["target"].astype(int).to_numpy()

    model = _build_model(random_state=random_state, model_type=model_type, calibrate=calibrate)
    model.fit(X_train, y_train)

    out = test.copy()
    out["p1_prob"] = _predict_prob(model, X_test)
    return out.sort_values("match_date").reset_index(drop=True)


def _market_probs(row: pd.Series) -> tuple[float, float]:
    p1 = float(pd.to_numeric(row.get("p1_bookie_implied"), errors="coerce"))
    p2 = float(pd.to_numeric(row.get("p2_bookie_implied"), errors="coerce"))
    if np.isfinite(p1) and np.isfinite(p2) and p1 > 0 and p2 > 0:
        total = p1 + p2
        if total > 0:
            return p1 / total, p2 / total

    o1 = float(pd.to_numeric(row.get("p1_odds"), errors="coerce"))
    o2 = float(pd.to_numeric(row.get("p2_odds"), errors="coerce"))
    fp1, fp2 = remove_vig_two_way(o1, o2)
    return fp1, fp2


def build_decisions(pred_df: pd.DataFrame) -> pd.DataFrame:
    d = pred_df.copy()
    d["p1_prob"] = _to_num(d["p1_prob"]).clip(lower=0.001, upper=0.999)
    d["p2_prob"] = 1.0 - d["p1_prob"]

    d["pick_side"] = np.where(d["p1_prob"] >= 0.5, "p1", "p2")
    d["our_prob"] = np.maximum(d["p1_prob"], d["p2_prob"])

    d["chosen_odds"] = np.where(d["pick_side"] == "p1", _to_num(d["p1_odds"]), _to_num(d["p2_odds"]))
    market_probs = d.apply(_market_probs, axis=1, result_type="expand")
    d[["market_p1", "market_p2"]] = market_probs
    d["bookie_implied"] = np.where(d["pick_side"] == "p1", d["market_p1"], d["market_p2"])

    d["edge"] = d["our_prob"] - d["bookie_implied"]
    d["expected_value"] = d["our_prob"] * d["chosen_odds"] - 1.0
    d["won"] = np.where(d["pick_side"] == "p1", d["target"].astype(int) == 1, d["target"].astype(int) == 0)
    d["pnl_unit"] = np.where(d["won"], d["chosen_odds"] - 1.0, -1.0)

    if "match_id" in d.columns:
        d = d.sort_values(["match_id", "our_prob"], ascending=[True, False])
        d = d.drop_duplicates(subset=["match_id"], keep="first")

    return d.reset_index(drop=True)


def _max_drawdown(curve: pd.Series) -> float:
    if curve.empty:
        return 0.0
    roll_max = curve.cummax()
    drawdown = (curve / roll_max) - 1.0
    return float(drawdown.min())


def _cagr(start: float, end: float, days: int) -> float:
    if start <= 0 or end <= 0 or days <= 0:
        return float("nan")
    return float((end / start) ** (365.0 / days) - 1.0)


def simulate_kelly(
    bets: pd.DataFrame,
    starting_bankroll: float,
    kelly_fraction: float,
    max_kelly_fraction: float,
) -> tuple[pd.DataFrame, float]:
    if bets.empty:
        return pd.DataFrame(columns=["match_date", "bankroll", "stake", "pnl"]), float(starting_bankroll)

    bankroll = float(starting_bankroll)
    records: list[dict[str, object]] = []

    for _, row in bets.sort_values("match_date").iterrows():
        odds = float(row["chosen_odds"])
        p = float(row["our_prob"])
        if odds <= 1:
            continue

        b = odds - 1.0
        q = 1.0 - p
        raw = ((b * p) - q) / b
        raw = max(0.0, raw)
        stake_fraction = min(max_kelly_fraction, raw * kelly_fraction)
        stake = bankroll * stake_fraction

        if stake <= 0:
            continue

        pnl = stake * (odds - 1.0) if bool(row["won"]) else -stake
        bankroll += pnl
        records.append(
            {
                "match_date": row["match_date"],
                "bankroll": bankroll,
                "stake": stake,
                "pnl": pnl,
                "stake_fraction": stake_fraction,
            }
        )

    equity = pd.DataFrame(records)
    return equity, float(bankroll)


def filter_bets(decisions: pd.DataFrame, prob_min: float, prob_max: float, edge_min: float) -> pd.DataFrame:
    valid = decisions.copy()
    valid = valid[np.isfinite(valid["our_prob"]) & np.isfinite(valid["bookie_implied"]) & np.isfinite(valid["chosen_odds"])]
    valid = valid[valid["chosen_odds"] > 1.0]
    return valid[(valid["our_prob"] >= prob_min) & (valid["our_prob"] <= prob_max) & (valid["edge"] >= edge_min)].copy()


def summarize_bets(
    bets: pd.DataFrame,
    starting_bankroll: float,
    kelly_fraction: float,
    max_kelly_fraction: float,
) -> dict[str, float]:
    if bets.empty:
        return {
            "n_bets": 0,
            "win_rate": float("nan"),
            "avg_odds": float("nan"),
            "avg_edge": float("nan"),
            "avg_ev": float("nan"),
            "profit_units": 0.0,
            "roi_flat": 0.0,
            "max_dd_flat": 0.0,
            "kelly_end_bankroll": starting_bankroll,
            "kelly_return": 0.0,
            "kelly_cagr": float("nan"),
            "max_dd_kelly": 0.0,
        }

    units_curve = bets["pnl_unit"].cumsum()
    profit_units = float(bets["pnl_unit"].sum())
    n_bets = int(len(bets))
    roi_flat = float(profit_units / n_bets)

    eq_df, final_bankroll = simulate_kelly(
        bets,
        starting_bankroll=starting_bankroll,
        kelly_fraction=kelly_fraction,
        max_kelly_fraction=max_kelly_fraction,
    )
    kelly_return = (final_bankroll / starting_bankroll) - 1.0 if starting_bankroll > 0 else float("nan")

    first_day = pd.to_datetime(bets["match_date"], errors="coerce").min()
    last_day = pd.to_datetime(bets["match_date"], errors="coerce").max()
    days = int((last_day - first_day).days) if pd.notna(first_day) and pd.notna(last_day) else 0

    return {
        "n_bets": n_bets,
        "win_rate": float(bets["won"].mean()),
        "avg_odds": float(bets["chosen_odds"].mean()),
        "avg_edge": float(bets["edge"].mean()),
        "avg_ev": float(bets["expected_value"].mean()),
        "profit_units": profit_units,
        "roi_flat": roi_flat,
        "max_dd_flat": _max_drawdown(units_curve + 100.0),
        "kelly_end_bankroll": float(final_bankroll),
        "kelly_return": float(kelly_return),
        "kelly_cagr": _cagr(starting_bankroll, final_bankroll, days),
        "max_dd_kelly": _max_drawdown(eq_df["bankroll"]) if not eq_df.empty else 0.0,
    }


def evaluate_predictions(pred_df: pd.DataFrame) -> dict[str, float]:
    y_true = pred_df["target"].astype(int).to_numpy()
    prob = pred_df["p1_prob"].astype(float).to_numpy()
    pred = (prob >= 0.5).astype(int)

    out = {
        "accuracy": float(accuracy_score(y_true, pred)),
        "log_loss": float(log_loss(y_true, prob, labels=[0, 1])),
        "brier": float(brier_score_loss(y_true, prob)),
    }
    try:
        out["roc_auc"] = float(roc_auc_score(y_true, prob))
    except Exception:  # noqa: BLE001
        out["roc_auc"] = float("nan")
    return out


def sweep_thresholds(
    decisions: pd.DataFrame,
    prob_mins: Iterable[float],
    edge_mins: Iterable[float],
    prob_max: float,
    starting_bankroll: float,
    kelly_fraction: float,
    max_kelly_fraction: float,
) -> pd.DataFrame:
    rows: list[dict[str, float]] = []

    for prob_min in prob_mins:
        for edge_min in edge_mins:
            bets = filter_bets(decisions, prob_min=prob_min, prob_max=prob_max, edge_min=edge_min)
            summary = summarize_bets(
                bets,
                starting_bankroll=starting_bankroll,
                kelly_fraction=kelly_fraction,
                max_kelly_fraction=max_kelly_fraction,
            )
            summary.update(
                {
                    "prob_min": float(prob_min),
                    "prob_max": float(prob_max),
                    "edge_min": float(edge_min),
                }
            )
            rows.append(summary)

    return pd.DataFrame(rows).sort_values(["roi_flat", "profit_units"], ascending=False).reset_index(drop=True)


def plot_equity(best_bets: pd.DataFrame, out_path: Path, starting_bankroll: float, kelly_fraction: float, max_kelly_fraction: float) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if best_bets.empty:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.set_title("No Bets Matched Filter")
        ax.set_xlabel("Date")
        ax.set_ylabel("Value")
        fig.tight_layout()
        fig.savefig(out_path, dpi=130)
        plt.close(fig)
        return

    flat = best_bets.sort_values("match_date").copy()
    flat["flat_units"] = flat["pnl_unit"].cumsum()

    eq_df, _ = simulate_kelly(best_bets, starting_bankroll, kelly_fraction, max_kelly_fraction)

    fig, ax1 = plt.subplots(figsize=(12, 6))
    ax1.plot(flat["match_date"], flat["flat_units"], label="Flat Units", color="#1f77b4")
    ax1.set_xlabel("Match Date")
    ax1.set_ylabel("Flat Profit (units)", color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")

    ax2 = ax1.twinx()
    if not eq_df.empty:
        ax2.plot(eq_df["match_date"], eq_df["bankroll"], label="Kelly Bankroll", color="#2ca02c")
    ax2.set_ylabel("Kelly Bankroll", color="#2ca02c")
    ax2.tick_params(axis="y", labelcolor="#2ca02c")

    ax1.set_title("Backtest Equity Curves")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_calibration(pred_df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    y = pred_df["target"].astype(int).to_numpy()
    p = pred_df["p1_prob"].astype(float).to_numpy()

    frac_pos, mean_pred = calibration_curve(y, p, n_bins=10, strategy="quantile")

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(mean_pred, frac_pos, marker="o", label="Model")
    ax.plot([0, 1], [0, 1], "--", label="Perfect")
    ax.set_xlabel("Predicted Win Probability")
    ax.set_ylabel("Observed Win Rate")
    ax.set_title("Calibration Curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def choose_best(sweep: pd.DataFrame, min_bets: int) -> pd.Series:
    eligible = sweep[sweep["n_bets"] >= min_bets]
    if eligible.empty:
        eligible = sweep
    if eligible.empty:
        raise ValueError("Sweep produced no rows")
    return eligible.sort_values(["roi_flat", "profit_units"], ascending=False).iloc[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Walk-forward backtest and threshold sweep")
    parser.add_argument("--model-table", default=str(settings.model_matches_path))
    parser.add_argument("--master", default=str(settings.master_matches_path))
    parser.add_argument("--out-dir", default=str(settings.data_dir / "backtest"))
    parser.add_argument("--step-days", type=int, default=365)
    parser.add_argument("--train-min-days", type=int, default=1460)
    parser.add_argument("--min-train-rows", type=int, default=50000)
    parser.add_argument("--prob-min-grid", default="0.55,0.60,0.65,0.70")
    parser.add_argument("--edge-min-grid", default="0.02,0.04,0.06")
    parser.add_argument("--prob-max", type=float, default=0.75)
    parser.add_argument("--start-bankroll", type=float, default=settings.starting_bankroll)
    parser.add_argument("--kelly-fraction", type=float, default=settings.kelly_fraction)
    parser.add_argument("--max-kelly-fraction", type=float, default=0.05)
    parser.add_argument("--min-bets", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-type", choices=["histgb", "xgb"], default="histgb")
    parser.add_argument("--calibrate", action="store_true", help="Calibrate each walk-forward model (slower)")
    parser.add_argument("--max-train-rows", type=int, default=120000)
    parser.add_argument("--max-windows", type=int, default=8)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    features = _load_features()
    table = load_model_table(Path(args.model_table), Path(args.master))

    _print(f"Loaded model table rows: {len(table)}")
    pred_df = walk_forward_predict(
        table,
        features=features,
        step_days=args.step_days,
        train_min_days=args.train_min_days,
        min_train_rows=args.min_train_rows,
        random_state=args.seed,
        model_type=args.model_type,
        calibrate=args.calibrate,
        max_train_rows=args.max_train_rows,
        max_windows=args.max_windows,
    )

    pred_metrics = evaluate_predictions(pred_df)
    decisions = build_decisions(pred_df)

    prob_grid = _parse_float_grid(args.prob_min_grid)
    edge_grid = _parse_float_grid(args.edge_min_grid)
    sweep = sweep_thresholds(
        decisions,
        prob_mins=prob_grid,
        edge_mins=edge_grid,
        prob_max=args.prob_max,
        starting_bankroll=args.start_bankroll,
        kelly_fraction=args.kelly_fraction,
        max_kelly_fraction=args.max_kelly_fraction,
    )

    best = choose_best(sweep, min_bets=args.min_bets)
    best_bets = filter_bets(
        decisions,
        prob_min=float(best["prob_min"]),
        prob_max=float(best["prob_max"]),
        edge_min=float(best["edge_min"]),
    )
    equity_df, final_bankroll = simulate_kelly(
        best_bets,
        starting_bankroll=args.start_bankroll,
        kelly_fraction=args.kelly_fraction,
        max_kelly_fraction=args.max_kelly_fraction,
    )

    pred_df.to_csv(out_dir / "backtest_predictions.csv", index=False)
    decisions.to_csv(out_dir / "backtest_decisions.csv", index=False)
    sweep.to_csv(out_dir / "threshold_sweep.csv", index=False)
    best_bets.to_csv(out_dir / "best_bets.csv", index=False)
    equity_df.to_csv(out_dir / "kelly_equity_curve.csv", index=False)

    plot_equity(
        best_bets,
        out_path=out_dir / "equity_curve.png",
        starting_bankroll=args.start_bankroll,
        kelly_fraction=args.kelly_fraction,
        max_kelly_fraction=args.max_kelly_fraction,
    )
    plot_calibration(pred_df, out_path=out_dir / "calibration_curve.png")

    summary = {
        "prediction_metrics": pred_metrics,
        "best_filter": {
            "prob_min": float(best["prob_min"]),
            "prob_max": float(best["prob_max"]),
            "edge_min": float(best["edge_min"]),
            "n_bets": int(best["n_bets"]),
            "roi_flat": float(best["roi_flat"]),
            "profit_units": float(best["profit_units"]),
            "win_rate": float(best["win_rate"]),
            "avg_edge": float(best["avg_edge"]),
            "avg_ev": float(best["avg_ev"]),
            "kelly_end_bankroll": float(final_bankroll),
            "kelly_return": float((final_bankroll / args.start_bankroll) - 1.0 if args.start_bankroll > 0 else np.nan),
            "kelly_cagr": float(best["kelly_cagr"]),
            "max_dd_flat": float(best["max_dd_flat"]),
            "max_dd_kelly": float(best["max_dd_kelly"]),
        },
    }
    save_json(out_dir / "backtest_summary.json", summary)

    _print(f"Saved predictions -> {out_dir / 'backtest_predictions.csv'}")
    _print(f"Saved threshold sweep -> {out_dir / 'threshold_sweep.csv'}")
    _print(f"Saved best bets -> {out_dir / 'best_bets.csv'}")
    _print(f"Saved summary -> {out_dir / 'backtest_summary.json'}")


if __name__ == "__main__":
    main()
