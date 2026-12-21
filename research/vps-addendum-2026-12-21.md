# VPS addendum (2026-12-21)

The forensic audit was written against a local clone whose `model_matches.csv` still dated **2026-03-29** (pre-`3c12705`) and whose `paper_ledger.csv` / `prediction_history.csv` were gitignored. This host is the live Contabo VPS (`vmi3162259`), git `b8530bc`, measured 2026-12-21.

Frozen numbers: [audit_metrics_2026-12-21.json](audit_metrics_2026-12-21.json).

HOLD_FILTERS still applies: 1u paper, live band unchanged, no stake increase.

## What the audit could not see here

| Artifact | Audit (local) | This VPS |
|---|---|---|
| `paper_ledger.csv` | Absent / not testable | **118** settled 1u, 70–48, **+19.39u**, ROI **0.1643**, last settle 2026-12-12, open 0 |
| `prediction_history.csv` | Absent | **2307** rows; 1001 correct / 517 incorrect / 789 pending (652 WTA + 137 ATP unmatched) |
| `model_matches.csv` | 134,572 odds rows (2026-03-29) | Rebuilt **2026-12-21 06:40 UTC**: **1,008,960** rows, **0** `p1_odds`, **`market_fair_p1 = 0.50` on 100%** |
| Weekly `06_backtest.py` (2026-12-20) | Headline 68% / 1,206 bets from older artifacts | **438,604** dual-orientation rows, **0 odds**, `best_bets` empty, `n_bets = 0` |
| `models/training_metrics.json` (2026-12-20) | Not quoted as constant-market | `market_accuracy = 0.50`, `market_log_loss = 0.693`, `market_brier = 0.25` — the market feature is a coin flip |

Paper CI still crosses zero; `scripts/paper_gate_decision.py` prints `TOKEN=HOLD_FILTERS`. Short live profit does not overturn the locked September live-filter backtest (`n=2707`, ROI **−0.0992**, CI entirely below 0).

## Code findings re-checked on HEAD `b8530bc`

| Rank | Finding | VPS status |
|---|---|---|
| 1 | Sackmann vs Kaggle name/date schism | **Confirmed.** `master_matches` n=1,047,361. `sackmann` 978,263 rows, **0 odds**. `kaggle:atp_tennis.csv` 69,098 rows, **100% of odds**. Names: `"Spencer William Gore"` vs `"Santoro F."`. `match_key()` is still `clean_player_name` + calendar date. |
| 2 | `_MASTER_KEEP_COLS` drops `best_odds_w/l` | **Confirmed live.** Master header has `best_odds_w` and no `w_odds`/`p1_odds`. `02_features.load_master` only keeps `w_odds,l_odds,p1_odds,p2_odds`. This morning's rebuild zeroed every market prior. |
| 3 | Live `surface="Hard"` default | **Confirmed.** `01_data_pull.py` `event.get("surface", "Hard")`. Odds API v4 events have no surface field. |
| 5 | Dual `(W,L)` / `(L,W)` rows, no `match_id` dedup | **Confirmed.** `model_matches` 1,008,960 = 2 × 504,480. `backtest_predictions` 438,604 = 2 × 219,302. |
| 6 | Backtest summary diluted by non-odds rows | **Confirmed, and currently worse.** Weekly summary accuracy **0.690** / Brier **0.199** is computed on a table with **zero odds**. The locked filter-edge file (`2026-09-21`) is the only remaining odds-aware ROI grid. |
| 7 | `build_player_state` exports pre-match `pre_*_elo` and `shift(1)` rolling stats | **Confirmed.** `04_predict_value.py` never loads `models/surface_elo.pkl`. |
| 11 | Retirement winner from set-count sort | **Confirmed.** `_winner_from_event` sorts `scores[].score` descending. `master_matches` has no `score` / `Comment` column, so historical settle cannot void W/O or 1st-set RET. |

## Consequence for the live bot

Until `_MASTER_KEEP_COLS` includes `best_odds_w`, `best_odds_l`, `fair_prob_w`, and `fair_prob_l` **and** `02_features.py` is rebuilt, every Sunday train fits XGBoost with a constant `market_fair_p1 = 0.50`. Residual/blend training is then fitting noise around a flat prior. Live scoring still consumes Odds API prices at 06:30, so paper slips can still fire, but they are not the market-residual model the docs describe.

P0.1 in the audit (restore odds columns) is a data-engineering fix, not a filter retune. Player-ID join, tour-tier split, surface map, dual-row removal, and state lag remain open.

## What this addendum does not recompute

The audit's clean ATP encompassing logit (`N=22,826`, 2015–2024) and the deduplicated live-filter ROI (`−7.61%` on 1,526 unique ATP matches) were computed off the March local artifacts. This host did not re-run that notebook. The locked `filter_edge/summary.json` live cell (`n=2707`, ROI −0.0992) is the production gate comparator and already has CI entirely below 0.
