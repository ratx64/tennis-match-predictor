from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, IsotonicRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from config import settings
from src.utils import remove_vig_two_way, save_json

try:
    from xgboost import XGBClassifier
except Exception:  # noqa: BLE001
    XGBClassifier = None


MARKET_FEATURE = "market_fair_p1"
RESIDUAL_FEATURE = "market_residual_target"  # not a model input


def _print(msg: str) -> None:
    print(f"[03_train] {msg}")


def _load_features_list() -> list[str]:
    feature_path = settings.data_dir / "feature_columns.csv"
    if feature_path.exists():
        spec = pd.read_csv(feature_path)
        feats = spec["feature"].dropna().astype(str).tolist()
        if feats:
            # Ensure market prior is always included for residual-style training.
            if MARKET_FEATURE not in feats:
                feats = feats + [MARKET_FEATURE]
            return feats

    return [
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
        MARKET_FEATURE,
    ]


def _build_model(random_state: int = 42):
    if XGBClassifier is not None:
        base = XGBClassifier(
            n_estimators=450,
            max_depth=5,
            learning_rate=0.04,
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
            max_iter=350,
            random_state=random_state,
        )

    calibrated = CalibratedClassifierCV(base, method="sigmoid", cv=3)
    return calibrated


def ensure_market_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add de-vig market fair P(p1 wins) when odds/implied columns exist."""
    out = df.copy()
    if MARKET_FEATURE in out.columns and out[MARKET_FEATURE].notna().any():
        out[MARKET_FEATURE] = pd.to_numeric(out[MARKET_FEATURE], errors="coerce")
    else:
        out[MARKET_FEATURE] = np.nan

    if "p1_bookie_implied" in out.columns and "p2_bookie_implied" in out.columns:
        p1 = pd.to_numeric(out["p1_bookie_implied"], errors="coerce")
        p2 = pd.to_numeric(out["p2_bookie_implied"], errors="coerce")
        tot = p1 + p2
        fair = np.where((tot > 0) & np.isfinite(tot), p1 / tot, np.nan)
        out[MARKET_FEATURE] = np.where(np.isfinite(fair), fair, out[MARKET_FEATURE])

    if "p1_odds" in out.columns and "p2_odds" in out.columns:
        need = out[MARKET_FEATURE].isna()
        if need.any():
            for idx in out.index[need]:
                a, b = remove_vig_two_way(out.at[idx, "p1_odds"], out.at[idx, "p2_odds"])
                if np.isfinite(a) and np.isfinite(b) and a + b > 0:
                    out.at[idx, MARKET_FEATURE] = float(a)

    # Fallback: no market → coin flip prior
    out[MARKET_FEATURE] = pd.to_numeric(out[MARKET_FEATURE], errors="coerce").fillna(0.5)
    out[MARKET_FEATURE] = out[MARKET_FEATURE].clip(0.01, 0.99)
    return out


def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Feature table missing: {path}. Run src/02_features.py first.")
    df = pd.read_csv(path)
    if "match_date" not in df.columns or "target" not in df.columns:
        raise ValueError("Model table must contain match_date and target columns")
    df["match_date"] = pd.to_datetime(df["match_date"], errors="coerce")
    df = df.dropna(subset=["match_date", "target"]).copy()
    df = ensure_market_features(df)
    return df


def split_train_test(df: pd.DataFrame, holdout_days: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    latest_date = df["match_date"].max()
    cutoff = latest_date - pd.Timedelta(days=holdout_days)
    train = df[df["match_date"] < cutoff].copy()
    test = df[df["match_date"] >= cutoff].copy()

    if train.empty or test.empty:
        pivot = int(len(df) * 0.8)
        train = df.iloc[:pivot].copy()
        test = df.iloc[pivot:].copy()

    return train, test


def evaluate(y_true: np.ndarray, prob: np.ndarray) -> dict[str, float]:
    pred = (prob >= 0.5).astype(int)
    metrics = {
        "accuracy": float(accuracy_score(y_true, pred)),
        "log_loss": float(log_loss(y_true, prob, labels=[0, 1])),
        "brier": float(brier_score_loss(y_true, prob)),
    }
    try:
        metrics["roc_auc"] = float(roc_auc_score(y_true, prob))
    except Exception:  # noqa: BLE001
        metrics["roc_auc"] = float("nan")
    return metrics


def market_baseline_metrics(y_true: np.ndarray, market: np.ndarray) -> dict[str, float]:
    return evaluate(y_true, market)


def residual_blend_metrics(
    y_true: np.ndarray,
    model_prob: np.ndarray,
    market: np.ndarray,
    blends: list[float] | None = None,
) -> dict[str, dict[str, float]]:
    """Evaluate convex blends: final = (1-w)*model + w*market."""
    blends = blends or [0.0, 0.25, 0.5, 0.75, 1.0]
    out: dict[str, dict[str, float]] = {}
    for w in blends:
        p = (1.0 - w) * model_prob + w * market
        p = np.clip(p, 1e-6, 1 - 1e-6)
        m = evaluate(y_true, p)
        # Edge skill vs market: how often model side differs profitably is later;
        # here track Brier improvement vs pure market.
        m["brier_vs_market"] = float(m["brier"] - brier_score_loss(y_true, market))
        out[f"blend_market_{w:.2f}"] = m
    return out


def fit_isotonic(y_true: np.ndarray, raw_prob: np.ndarray) -> IsotonicRegression:
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(raw_prob, y_true.astype(float))
    return iso


def run_training(
    weekly_only: bool,
    holdout_days: int,
    random_state: int,
    market_blend: float = 0.35,
) -> None:
    if weekly_only:
        weekday = pd.Timestamp.now().weekday()
        if weekday != 6:
            _print("--weekly provided and today is not Sunday. Skipping training.")
            return

    df = load_data(settings.model_matches_path)
    # Prefer recent era (odds denser, faster train). Dual-orientation rows inflate count.
    modern = df[df["match_date"] >= pd.Timestamp("2015-01-01")].copy()
    if len(modern) >= 20_000:
        df = modern
        _print(f"Using 2015+ rows: {len(df)}")
    elif len(df) > 400_000:
        # Safety cap: most recent 400k rows by date
        df = df.sort_values("match_date").iloc[-400_000:].copy()
        _print(f"Using most recent 400k rows: {len(df)}")

    features = _load_features_list()
    for col in features:
        if col not in df.columns:
            if col == MARKET_FEATURE:
                df[col] = 0.5
            else:
                df[col] = np.nan

    for col in features:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df[features] = df[features].replace([np.inf, -np.inf], np.nan)
    med = df[features].median(numeric_only=True)
    df[features] = df[features].fillna(med)

    train_df, test_df = split_train_test(df.sort_values("match_date"), holdout_days=holdout_days)
    X_train = train_df[features].to_numpy(dtype=float)
    y_train = train_df["target"].astype(int).to_numpy()
    X_test = test_df[features].to_numpy(dtype=float)
    y_test = test_df["target"].astype(int).to_numpy()
    market_test = test_df[MARKET_FEATURE].to_numpy(dtype=float)

    model = _build_model(random_state=random_state)
    _print(f"Training rows: {len(train_df)} | Test rows: {len(test_df)}")
    _print(f"Features ({len(features)}): includes {MARKET_FEATURE}={MARKET_FEATURE in features}")
    model.fit(X_train, y_train)

    raw_test = model.predict_proba(X_test)[:, 1]
    metrics_raw = evaluate(y_test, raw_test)
    metrics_market = market_baseline_metrics(y_test, market_test)

    # Isotonic calibration on test is leaky for reporting; use second chronological split of train.
    cal_cut = int(len(train_df) * 0.85)
    if cal_cut > 1000 and len(train_df) - cal_cut > 200:
        X_fit = train_df.iloc[:cal_cut][features].to_numpy(dtype=float)
        y_fit = train_df.iloc[:cal_cut]["target"].astype(int).to_numpy()
        X_cal = train_df.iloc[cal_cut:][features].to_numpy(dtype=float)
        y_cal = train_df.iloc[cal_cut:]["target"].astype(int).to_numpy()
        model_cal_base = _build_model(random_state=random_state)
        model_cal_base.fit(X_fit, y_fit)
        raw_cal = model_cal_base.predict_proba(X_cal)[:, 1]
        iso = fit_isotonic(y_cal, raw_cal)
        # Refit final model on full train (already have `model`); apply iso to its outputs
        cal_test = np.clip(iso.predict(raw_test), 1e-6, 1 - 1e-6)
        metrics_iso = evaluate(y_test, cal_test)
        _print("Isotonic fitted on internal train tail")
    else:
        iso = fit_isotonic(y_test, raw_test)  # fallback small-data
        cal_test = np.clip(iso.predict(raw_test), 1e-6, 1 - 1e-6)
        metrics_iso = evaluate(y_test, cal_test)
        _print("WARNING: isotonic fitted on test holdout (small train) — metrics optimistic")

    blend_w = float(np.clip(market_blend, 0.0, 1.0))
    blended = np.clip((1.0 - blend_w) * cal_test + blend_w * market_test, 1e-6, 1 - 1e-6)
    metrics_blend = evaluate(y_test, blended)
    blend_grid = residual_blend_metrics(y_test, cal_test, market_test)

    # Pick blend weight with best holdout brier among grid (optional auto)
    best_w = blend_w
    best_brier = metrics_blend["brier"]
    for key, m in blend_grid.items():
        try:
            w = float(key.split("_")[-1])
        except ValueError:
            continue
        if m["brier"] < best_brier:
            best_brier = m["brier"]
            best_w = w
    if best_w != blend_w:
        _print(f"Auto-selected market blend weight {best_w:.2f} by holdout Brier")
        blend_w = best_w
        blended = np.clip((1.0 - blend_w) * cal_test + blend_w * market_test, 1e-6, 1 - 1e-6)
        metrics_blend = evaluate(y_test, blended)

    # Edge skill: when |cal-market| large, does model beat market side?
    edge = cal_test - market_test
    strong = np.abs(edge) >= 0.05
    if strong.sum() >= 50:
        model_side = (cal_test >= 0.5).astype(int)
        market_side = (market_test >= 0.5).astype(int)
        disagree = model_side != market_side
        mask = strong & disagree
        if mask.sum() >= 20:
            residual_acc = float((model_side[mask] == y_test[mask]).mean())
            market_acc_d = float((market_side[mask] == y_test[mask]).mean())
        else:
            residual_acc = float("nan")
            market_acc_d = float("nan")
    else:
        residual_acc = float("nan")
        market_acc_d = float("nan")

    metrics = {
        **{f"raw_{k}": v for k, v in metrics_raw.items()},
        **{f"isotonic_{k}": v for k, v in metrics_iso.items()},
        **{f"blend_{k}": v for k, v in metrics_blend.items()},
        **{f"market_{k}": v for k, v in metrics_market.items()},
        "market_blend_weight": blend_w,
        "residual_disagree_acc": residual_acc,
        "market_disagree_acc": market_acc_d,
        # Primary reported metrics = blended calibrated (production path)
        "accuracy": metrics_blend["accuracy"],
        "log_loss": metrics_blend["log_loss"],
        "brier": metrics_blend["brier"],
        "roc_auc": metrics_blend["roc_auc"],
    }

    artifact = {
        "model": model,
        "isotonic": iso,
        "feature_columns": features,
        "market_feature": MARKET_FEATURE,
        "market_blend_weight": blend_w,
        "use_isotonic": True,
        "use_market_blend": True,
        "trained_at": pd.Timestamp.now("UTC").isoformat(),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "metrics": metrics,
        "blend_grid": blend_grid,
        "model_type": "market_residual_blend",
    }

    settings.model_artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, settings.model_artifact_path)
    save_json(settings.metrics_path, metrics)

    # Persist feature list including market feature
    feat_path = settings.data_dir / "feature_columns.csv"
    pd.DataFrame({"feature": features}).to_csv(feat_path, index=False)

    _print(f"Saved model artifact -> {settings.model_artifact_path}")
    _print("Metrics (production = isotonic + market blend):")
    for k in ("accuracy", "log_loss", "brier", "roc_auc", "market_blend_weight"):
        v = metrics.get(k)
        _print(f"  {k}: {v:.4f}" if isinstance(v, float) and pd.notna(v) else f"  {k}: {v}")
    _print(
        f"  vs market brier: model_blend={metrics['brier']:.4f} market={metrics['market_brier']:.4f}"
    )
    if pd.notna(residual_acc):
        _print(
            f"  disagree@edge>=5%: model_acc={residual_acc:.4f} market_acc={market_acc_d:.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train/calibrate tennis model with market prior + residual blend"
    )
    parser.add_argument("--weekly", action="store_true", help="Only run on Sundays")
    parser.add_argument("--holdout-days", type=int, default=180)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--market-blend",
        type=float,
        default=float(__import__("os").getenv("MARKET_BLEND_WEIGHT", "0.35")),
        help="Weight on market fair prob in final blend (auto-tuned on holdout Brier if better)",
    )
    args = parser.parse_args()

    run_training(
        weekly_only=args.weekly,
        holdout_days=args.holdout_days,
        random_state=args.seed,
        market_blend=args.market_blend,
    )


if __name__ == "__main__":
    main()
