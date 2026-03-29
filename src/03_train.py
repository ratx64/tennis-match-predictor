from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from config import settings
from src.utils import save_json

try:
    from xgboost import XGBClassifier
except Exception:  # noqa: BLE001
    XGBClassifier = None


def _print(msg: str) -> None:
    print(f"[03_train] {msg}")


def _load_features_list() -> list[str]:
    feature_path = settings.data_dir / "feature_columns.csv"
    if feature_path.exists():
        spec = pd.read_csv(feature_path)
        feats = spec["feature"].dropna().astype(str).tolist()
        if feats:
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


def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Feature table missing: {path}. Run src/02_features.py first.")
    df = pd.read_csv(path)
    if "match_date" not in df.columns or "target" not in df.columns:
        raise ValueError("Model table must contain match_date and target columns")
    df["match_date"] = pd.to_datetime(df["match_date"], errors="coerce")
    df = df.dropna(subset=["match_date", "target"]).copy()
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


def run_training(weekly_only: bool, holdout_days: int, random_state: int) -> None:
    if weekly_only:
        weekday = pd.Timestamp.now().weekday()
        if weekday != 6:
            _print("--weekly provided and today is not Sunday. Skipping training.")
            return

    df = load_data(settings.model_matches_path)
    features = _load_features_list()
    missing = [f for f in features if f not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")

    for col in features:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df[features] = df[features].replace([np.inf, -np.inf], np.nan)
    df[features] = df[features].fillna(df[features].median(numeric_only=True))

    train_df, test_df = split_train_test(df.sort_values("match_date"), holdout_days=holdout_days)
    X_train = train_df[features].to_numpy(dtype=float)
    y_train = train_df["target"].astype(int).to_numpy()
    X_test = test_df[features].to_numpy(dtype=float)
    y_test = test_df["target"].astype(int).to_numpy()

    model = _build_model(random_state=random_state)
    _print(f"Training rows: {len(train_df)} | Test rows: {len(test_df)}")
    model.fit(X_train, y_train)

    test_prob = model.predict_proba(X_test)[:, 1]
    metrics = evaluate(y_test, test_prob)

    artifact = {
        "model": model,
        "feature_columns": features,
        "trained_at": pd.Timestamp.now("UTC").isoformat(),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "metrics": metrics,
    }

    settings.model_artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, settings.model_artifact_path)
    save_json(settings.metrics_path, metrics)

    _print(f"Saved model artifact -> {settings.model_artifact_path}")
    _print("Metrics:")
    for k, v in metrics.items():
        _print(f"  {k}: {v:.4f}" if pd.notna(v) else f"  {k}: nan")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train/calibrate tennis match win probability model")
    parser.add_argument("--weekly", action="store_true", help="Only run on Sundays")
    parser.add_argument("--holdout-days", type=int, default=180)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_training(weekly_only=args.weekly, holdout_days=args.holdout_days, random_state=args.seed)


if __name__ == "__main__":
    main()

