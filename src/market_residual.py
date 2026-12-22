"""L2 market-residual logit with market log-odds as an offset (no intercept).

logit p̂ = logit(p_market) + θᵀ x,  ||θ||₂² penalized.
x are anti-symmetric match diffs. Scaling is std-only (no centering) so
p(x, p_mkt) = 1 - p(-x, 1-p_mkt).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.metrics import brier_score_loss, log_loss

from src.devig import fair_p1_array, logit
from src.utils import week_monday

RESIDUAL_FEATURES = [
    "blended_elo_diff",
    "rolling_serve_win_diff",
    "rolling_return_win_diff",
    "h2h_diff",
    "fatigue_diff",
]

# Fixed, sign-preserving scales (not estimated). Std scaling is applied on top.
_FIXED_SCALE = {
    "blended_elo_diff": 100.0,
    "rolling_serve_win_diff": 0.01,  # store as percentage points
    "rolling_return_win_diff": 0.01,
    "h2h_diff": 1.0,
    "fatigue_diff": 10.0,
}

LAMBDAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, None)


def sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    zc = np.clip(np.asarray(z, dtype=np.float64), -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-zc))


def log_loss_vec(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    y = np.asarray(y, dtype=np.float64)
    return -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))


def prepare_residual_x(df: pd.DataFrame, features: list[str] | None = None) -> np.ndarray:
    features = features or RESIDUAL_FEATURES
    cols = []
    for name in features:
        series = pd.to_numeric(df[name], errors="coerce") if name in df.columns else np.nan
        scale = _FIXED_SCALE.get(name, 1.0)
        cols.append(np.asarray(series, dtype=np.float64) / scale)
    x = np.column_stack(cols)
    x = np.where(np.isfinite(x), x, 0.0)
    return x


class OffsetLogisticL2:
    """Binomial logit with offset and L2 penalty on θ, no intercept."""

    def __init__(self, lam: float = 1.0) -> None:
        self.lam = float(lam)
        self.coef_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray, offset: np.ndarray) -> "OffsetLogisticL2":
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        offset = np.asarray(offset, dtype=np.float64)
        std = np.std(x, axis=0, ddof=0)
        std = np.where(std > 1e-8, std, 1.0)
        xs = x / std
        n, p = xs.shape
        lam = self.lam

        def nll(theta: np.ndarray) -> float:
            z = offset + xs @ theta
            p_hat = np.clip(sigmoid(z), 1e-12, 1.0 - 1e-12)
            ll = float(np.sum(y * np.log(p_hat) + (1.0 - y) * np.log(1.0 - p_hat)))
            return -ll + 0.5 * lam * float(np.dot(theta, theta))

        def grad(theta: np.ndarray) -> np.ndarray:
            z = offset + xs @ theta
            p_hat = sigmoid(z)
            return xs.T @ (p_hat - y) + lam * theta

        theta0 = np.zeros(p, dtype=np.float64)
        result = minimize(nll, theta0, jac=grad, method="L-BFGS-B")
        self.coef_ = np.asarray(result.x, dtype=np.float64) / std
        self.scale_ = std
        return self

    def predict_proba(self, x: np.ndarray, offset: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("OffsetLogisticL2 is not fitted")
        z = np.asarray(offset, dtype=np.float64) + np.asarray(x, dtype=np.float64) @ self.coef_
        return np.clip(sigmoid(z), 1e-6, 1.0 - 1e-6)


def predict_pure_market(offset: np.ndarray) -> np.ndarray:
    return np.clip(sigmoid(offset), 1e-6, 1.0 - 1e-6)


def fit_lambda(
    x_train: np.ndarray,
    y_train: np.ndarray,
    offset_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    offset_val: np.ndarray,
    lambdas: tuple = LAMBDAS,
) -> tuple[float | None, dict[str, float]]:
    """Pick λ (None = pure market) by inner-validation log loss. Ties prefer market."""
    scores: dict[str, float] = {}
    best_lam: float | None = None
    best_ll = float("inf")
    for lam in lambdas:
        if lam is None:
            p = predict_pure_market(offset_val)
            key = "market"
        else:
            model = OffsetLogisticL2(lam=float(lam)).fit(x_train, y_train, offset_train)
            p = model.predict_proba(x_val, offset_val)
            key = f"{lam:g}"
        ll = float(log_loss(y_val, p, labels=[0, 1]))
        scores[key] = ll
        # Strict improvement required to beat pure market; ties keep market.
        better = ll < best_ll - 1e-12 if best_lam is not None else ll < best_ll
        if better:
            best_ll = ll
            best_lam = lam
    if "market" in scores and (best_lam is not None) and scores["market"] <= best_ll + 1e-12:
        best_lam = None
    return best_lam, scores


def predict_with_lambda(
    lam: float | None,
    x_train: np.ndarray,
    y_train: np.ndarray,
    offset_train: np.ndarray,
    x_pred: np.ndarray,
    offset_pred: np.ndarray,
) -> np.ndarray:
    if lam is None:
        return predict_pure_market(offset_pred)
    model = OffsetLogisticL2(lam=float(lam)).fit(x_train, y_train, offset_train)
    return model.predict_proba(x_pred, offset_pred)


@dataclass
class MeanSE:
    mean: float
    se: float
    n: int
    n_clusters: int

    @property
    def t(self) -> float:
        if self.se <= 0:
            return float("nan")
        return self.mean / self.se

    def p_one_sided_neg(self) -> float:
        """P(mean < 0) under H0 mean=0, i.e. Φ(t)."""
        t = self.t
        if not np.isfinite(t):
            return float("nan")
        return float(norm.cdf(t))


def cluster_mean_se(values: np.ndarray, clusters: np.ndarray) -> MeanSE:
    v = np.asarray(values, dtype=np.float64)
    n = len(v)
    mu = float(np.mean(v))
    psi = v - mu
    frame = pd.DataFrame({"psi": psi, "c": np.asarray(clusters)})
    grouped = frame.groupby("c", sort=False)["psi"].sum()
    g = int(len(grouped))
    if g <= 1:
        se = float(np.std(v, ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
        return MeanSE(mean=mu, se=se, n=n, n_clusters=g)
    var = (g / (g - 1.0)) * float((grouped.to_numpy() ** 2).sum()) / (n**2)
    se = float(np.sqrt(max(var, 0.0)))
    return MeanSE(mean=mu, se=se, n=n, n_clusters=g)


def diebold_mariano(
    y: np.ndarray,
    p_model: np.ndarray,
    p_market: np.ndarray,
    clusters: np.ndarray,
) -> dict[str, float]:
    d = log_loss_vec(y, p_model) - log_loss_vec(y, p_market)
    stats = cluster_mean_se(d, clusters)
    return {
        "delta_log_loss": stats.mean,
        "se": stats.se,
        "t": stats.t,
        "p_one_sided": stats.p_one_sided_neg(),
        "n": float(stats.n),
        "n_clusters": float(stats.n_clusters),
        "model_log_loss": float(log_loss(y, p_model, labels=[0, 1])),
        "market_log_loss": float(log_loss(y, p_market, labels=[0, 1])),
        "model_brier": float(brier_score_loss(y, p_model)),
        "market_brier": float(brier_score_loss(y, p_market)),
        "model_acc": float(((p_model >= 0.5).astype(int) == y).mean()),
        "market_acc": float(((p_market >= 0.5).astype(int) == y).mean()),
    }


def _logistic_mle(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unpenalized logistic with intercept. Returns (coef including intercept, se)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(y)
    xb = np.column_stack([np.ones(n), x])

    def nll(beta: np.ndarray) -> float:
        p = np.clip(sigmoid(xb @ beta), 1e-12, 1.0 - 1e-12)
        return -float(np.sum(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    def grad(beta: np.ndarray) -> np.ndarray:
        p = sigmoid(xb @ beta)
        return xb.T @ (p - y)

    beta0 = np.zeros(xb.shape[1], dtype=np.float64)
    result = minimize(nll, beta0, jac=grad, method="L-BFGS-B")
    beta = np.asarray(result.x, dtype=np.float64)
    p = np.clip(sigmoid(xb @ beta), 1e-8, 1.0 - 1e-8)
    w = p * (1.0 - p)
    hess = xb.T @ (xb * w[:, None])
    try:
        cov = np.linalg.inv(hess)
        se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    except np.linalg.LinAlgError:
        se = np.full(beta.shape, np.nan)
    return beta, se


def encompassing_test(
    y: np.ndarray,
    p_model: np.ndarray,
    p_market: np.ndarray,
) -> dict[str, float]:
    """y ~ β0 + β_mkt logit(p_mkt) + β_res (logit(p_hat)-logit(p_mkt))."""
    y = np.asarray(y, dtype=int)
    logit_mkt = logit(p_market)
    logit_hat = logit(p_model)
    residual = logit_hat - logit_mkt
    beta, se = _logistic_mle(np.column_stack([logit_mkt, residual]), y.astype(float))
    names = ["intercept", "beta_mkt", "beta_res"]
    out: dict[str, float] = {}
    for i, name in enumerate(names):
        z = beta[i] / se[i] if np.isfinite(se[i]) and se[i] > 0 else float("nan")
        p_two = float(2.0 * (1.0 - norm.cdf(abs(z)))) if np.isfinite(z) else float("nan")
        p_one_pos = float(1.0 - norm.cdf(z)) if np.isfinite(z) else float("nan")
        out[name] = float(beta[i])
        out[f"{name}_se"] = float(se[i])
        out[f"{name}_z"] = float(z) if np.isfinite(z) else float("nan")
        out[f"{name}_p"] = p_two
        out[f"{name}_p_one_sided_pos"] = p_one_pos
    return out


def calibration_slope(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """y ~ α + β logit(p). Ideal α=0, β=1."""
    beta, se = _logistic_mle(logit(p).reshape(-1, 1), np.asarray(y, dtype=float))
    return {
        "intercept": float(beta[0]),
        "slope": float(beta[1]),
        "intercept_se": float(se[0]),
        "slope_se": float(se[1]),
    }


def attach_market_probs(df: pd.DataFrame, method: str = "power") -> pd.DataFrame:
    out = df.copy()
    out["p_market"] = fair_p1_array(out["p1_odds"], out["p2_odds"], method=method)
    out = out[np.isfinite(out["p_market"])].copy()
    out["p_market"] = out["p_market"].clip(1e-6, 1.0 - 1e-6)
    out["logit_market"] = logit(out["p_market"].to_numpy())
    out["match_week"] = [week_monday(d) for d in out["match_date"]]
    return out.reset_index(drop=True)


def nested_walk_forward(
    df: pd.DataFrame,
    *,
    dev_start: pd.Timestamp,
    holdout_start: pd.Timestamp,
    step_days: int = 28,
    inner_frac: float = 0.8,
    features: list[str] | None = None,
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    """Expanding-window OOS predictions on [dev_start, holdout_start)."""
    features = features or RESIDUAL_FEATURES
    work = df.sort_values("match_date").reset_index(drop=True)
    x_all = prepare_residual_x(work, features)
    y_all = work["target"].astype(int).to_numpy()
    offset_all = work["logit_market"].to_numpy()
    dates = pd.to_datetime(work["match_date"])

    records: list[dict[str, object]] = []
    pred = np.full(len(work), np.nan, dtype=np.float64)
    t = pd.Timestamp(dev_start)
    end = pd.Timestamp(holdout_start)
    step = pd.Timedelta(days=int(step_days))

    while t < end:
        t_next = min(t + step, end)
        train_idx = np.where(dates < t)[0]
        test_idx = np.where((dates >= t) & (dates < t_next))[0]
        if len(train_idx) < 500 or len(test_idx) == 0:
            t = t_next
            continue
        cut = train_idx[int(len(train_idx) * inner_frac)]
        inner_train = train_idx[train_idx < cut]
        inner_val = train_idx[train_idx >= cut]
        if len(inner_train) < 300 or len(inner_val) < 80:
            lam: float | None = None
            inner_scores: dict[str, float] = {}
        else:
            lam, inner_scores = fit_lambda(
                x_all[inner_train],
                y_all[inner_train],
                offset_all[inner_train],
                x_all[inner_val],
                y_all[inner_val],
                offset_all[inner_val],
            )
        p = predict_with_lambda(
            lam,
            x_all[train_idx],
            y_all[train_idx],
            offset_all[train_idx],
            x_all[test_idx],
            offset_all[test_idx],
        )
        pred[test_idx] = p
        records.append(
            {
                "window_start": t.strftime("%Y-%m-%d"),
                "window_end": t_next.strftime("%Y-%m-%d"),
                "n_train": int(len(train_idx)),
                "n_test": int(len(test_idx)),
                "lambda": None if lam is None else float(lam),
                "inner_scores": inner_scores,
            }
        )
        t = t_next

    scored = work.copy()
    scored["p_model"] = pred
    scored = scored[np.isfinite(scored["p_model"])].copy()
    return scored.reset_index(drop=True), records


def score_holdout(
    df: pd.DataFrame,
    *,
    holdout_start: pd.Timestamp,
    lam: float | None,
    features: list[str] | None = None,
) -> pd.DataFrame:
    features = features or RESIDUAL_FEATURES
    work = df.sort_values("match_date").reset_index(drop=True)
    dates = pd.to_datetime(work["match_date"])
    train = dates < pd.Timestamp(holdout_start)
    test = dates >= pd.Timestamp(holdout_start)
    x = prepare_residual_x(work, features)
    y = work["target"].astype(int).to_numpy()
    offset = work["logit_market"].to_numpy()
    p = predict_with_lambda(lam, x[train], y[train], offset[train], x[test], offset[test])
    out = work.loc[test].copy()
    out["p_model"] = p
    return out.reset_index(drop=True)


def gate_verdict(dm: dict[str, float], enc: dict[str, float], cal: dict[str, float]) -> str:
    n = dm.get("n") or 0
    delta = dm.get("delta_log_loss")
    p_dm = dm.get("p_one_sided")
    beta = enc.get("beta_res")
    p_beta = enc.get("beta_res_p_one_sided_pos")
    slope = cal.get("slope")
    if delta is None or not np.isfinite(delta) or n < 1:
        return "INCONCLUSIVE"
    if delta >= 0 or (beta is not None and np.isfinite(beta) and beta <= 0):
        if n >= 3000:
            return "REJECT"
        return "INCONCLUSIVE"
    dm_ok = p_dm is not None and p_dm < 0.025
    enc_ok = p_beta is not None and p_beta < 0.025
    slope_ok = slope is None or (0.92 <= slope <= 1.08)
    if dm_ok and enc_ok and slope_ok and n >= 3000:
        return "ACCEPT"
    if delta < 0 and beta is not None and beta > 0 and n < 3000:
        return "INCONCLUSIVE"
    if delta < 0 and (p_dm is not None and p_dm < 0.15) and (beta is not None and beta > 0):
        return "INCONCLUSIVE"
    if n >= 3000:
        return "REJECT"
    return "INCONCLUSIVE"
