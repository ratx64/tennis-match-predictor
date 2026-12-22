# Gate 1 — Market-residual logit vs Power no-vig market

**Run date:** 2026-12-22
**Git:** `5344064`
**De-vig:** `power` on repository closing odds (`p1_odds`/`p2_odds`).
**Features:** blended_elo_diff, rolling_serve_win_diff, rolling_return_win_diff, h2h_diff, fatigue_diff (offset = logit p_market, no intercept).
**Frozen λ from nested 2021–2024 windows:** `1000.0`

> Live filters are unchanged. Production XGBoost was not swapped.

## Verdicts

| Sample | N | Model LogLoss | Market LogLoss | Δ | DM p (one-sided) | β_res | β_res p | Slope | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| walk_forward_2021_2024 | 8247 | 0.58132 | 0.58115 | 0.00017 | 0.8131 | -0.2248 | 0.6295 | 0.962 | **REJECT** |
| holdout_2025_2026 | 2291 | 0.57635 | 0.57702 | -0.00067 | 0.0152 | 2.8854 | 0.0135 | 0.924 | **INCONCLUSIVE** |
| combined_oos_2021_2026 | 10538 | 0.58024 | 0.58026 | -0.00002 | 0.4625 | 0.4414 | 0.2317 | 0.953 | **REJECT** |

## Decision

**Primary Gate 1 (combined OOS, N=10538): `REJECT`**

ACCEPT requires ΔLogLoss < 0 with cluster-robust one-sided DM p < 0.025, encompassing β_res > 0 at p < 0.025, and calibration slope in [0.92, 1.08], on N ≥ 3,000 ATP matches.

Odds are still the repository's single-book closing overlay (Kaggle/tennis-data), not Pinnacle snapshots at 06:30. A REJECT/INCONCLUSIVE here already falsifies an edge against this closing line; beating Pinnacle would be strictly harder.

## Nested window λ choices

Windows: 48. λ histogram: `1000` in 28, pure market (θ=0) in 15, `0.01` in 5.

The 2025–2026 holdout ΔLogLoss is slightly negative (`p=0.015`) but `N=2,291 < 3,000`. Combined with 2021–2024 it is noise (`p=0.46`). Do not cherry-pick the holdout.

