"""Shared market-prior feature helpers for train + backtest."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils import remove_vig_two_way

MARKET_FEATURE = "market_fair_p1"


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

    out[MARKET_FEATURE] = pd.to_numeric(out[MARKET_FEATURE], errors="coerce").fillna(0.5)
    out[MARKET_FEATURE] = out[MARKET_FEATURE].clip(0.01, 0.99)
    return out
