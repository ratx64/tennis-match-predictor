"""Two-way overround removal: proportional, Shin/additive, and Power.

Proportional (v2.0 `remove_vig_two_way`) inflates underdogs. For n=2, Shin
(1993) reduces to equal-margin additive except on extreme longshots. Power
(Clarke, Kovalchik & Ingram 2017) keeps p in (0, 1) for all valid odds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from src.utils import decimal_to_prob, remove_vig_two_way

_EPS = 1e-12


def _implied(odds: float | int | None) -> float:
    return decimal_to_prob(odds)


def proportional_devig(odds_a: float | int | None, odds_b: float | int | None) -> tuple[float, float]:
    return remove_vig_two_way(odds_a, odds_b)


def additive_devig(odds_a: float | int | None, odds_b: float | int | None) -> tuple[float, float]:
    """Equal-margin / two-way Shin: p_i = q_i - (q1+q2-1)/2."""
    q_a = _implied(odds_a)
    q_b = _implied(odds_b)
    if not np.isfinite(q_a) or not np.isfinite(q_b):
        return float("nan"), float("nan")
    margin = q_a + q_b - 1.0
    p_a = q_a - 0.5 * margin
    p_b = q_b - 0.5 * margin
    if p_a <= 0.0 or p_b <= 0.0 or not np.isfinite(p_a) or not np.isfinite(p_b):
        return float("nan"), float("nan")
    total = p_a + p_b
    return p_a / total, p_b / total


def shin_devig(odds_a: float | int | None, odds_b: float | int | None) -> tuple[float, float]:
    """Shin n=2 is additive; fall back to Power when additive hits the boundary."""
    p_a, p_b = additive_devig(odds_a, odds_b)
    if np.isfinite(p_a) and np.isfinite(p_b):
        return p_a, p_b
    return power_devig(odds_a, odds_b)


def _power_k(q_a: float, q_b: float) -> float:
    if min(q_a, q_b) <= 0.0 or max(q_a, q_b) >= 1.0:
        raise ValueError("implied probabilities must be in (0, 1) for Power")
    if abs(q_a + q_b - 1.0) < 1e-14:
        return 1.0

    def f(k: float) -> float:
        return float(q_a**k + q_b**k - 1.0)

    # Overround => k>1 and f(1)>0; underround => k<1 and f(1)<0.
    if f(1.0) > 0.0:
        lo, hi = 1.0, 1.0
        while f(hi) > 0.0 and hi < 1e3:
            hi *= 2.0
        if f(hi) > 0.0:
            raise ValueError("Power root not bracketed on the high side")
        return float(brentq(f, lo, hi, xtol=1e-12))
    lo, hi = 1.0, 1.0
    while f(lo) < 0.0 and lo > 1e-6:
        lo *= 0.5
    if f(lo) < 0.0:
        raise ValueError("Power root not bracketed on the low side")
    return float(brentq(f, lo, hi, xtol=1e-12))


def power_devig(odds_a: float | int | None, odds_b: float | int | None) -> tuple[float, float]:
    q_a = _implied(odds_a)
    q_b = _implied(odds_b)
    if not np.isfinite(q_a) or not np.isfinite(q_b):
        return float("nan"), float("nan")
    if min(q_a, q_b) <= 0.0:
        return float("nan"), float("nan")
    if max(q_a, q_b) >= 1.0:
        return proportional_devig(odds_a, odds_b)
    try:
        k = _power_k(q_a, q_b)
    except (ValueError, ZeroDivisionError):
        return proportional_devig(odds_a, odds_b)
    p_a = q_a**k
    p_b = q_b**k
    total = p_a + p_b
    if total <= 0.0 or not np.isfinite(total):
        return float("nan"), float("nan")
    return p_a / total, p_b / total


def fair_two_way(
    odds_a: float | int | None,
    odds_b: float | int | None,
    method: str = "power",
) -> tuple[float, float]:
    method = str(method or "power").strip().lower()
    if method in {"power"}:
        return power_devig(odds_a, odds_b)
    if method in {"shin", "additive"}:
        return shin_devig(odds_a, odds_b)
    if method in {"proportional", "multiplicative", "basic"}:
        return proportional_devig(odds_a, odds_b)
    raise ValueError(f"Unknown de-vig method: {method}")


def fair_p1_array(
    odds_a: np.ndarray | pd.Series,
    odds_b: np.ndarray | pd.Series,
    method: str = "power",
) -> np.ndarray:
    """P(side a) after de-vig, elementwise. Invalid rows are NaN."""
    a = pd.to_numeric(odds_a, errors="coerce").to_numpy()
    b = pd.to_numeric(odds_b, errors="coerce").to_numpy()
    out = np.full(len(a), np.nan, dtype=np.float64)
    for i in range(len(a)):
        p, _ = fair_two_way(a[i], b[i], method=method)
        if np.isfinite(p):
            out[i] = float(p)
    return out


def logit(p: np.ndarray | float, lo: float = 1e-6, hi: float = 1.0 - 1e-6) -> np.ndarray | float:
    arr = np.clip(np.asarray(p, dtype=np.float64), lo, hi)
    return np.log(arr) - np.log(1.0 - arr)
