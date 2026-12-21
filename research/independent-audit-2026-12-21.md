# Moneyball Tennis BetBot v2.0 — Independent Forensic Quantitative Research & Edge Validation

**Audit Date:** 2026-12-21  
**Audited Repository:** `moneyball-tennis-bets` (HEAD `b8530bc`, 2026-12-21; local artifacts generated 2026-03-29)  
**Scope:** End-to-end forensic inspection of source code, SQLite/CSV ledgers, trained model binaries, 997,616-row master dataset, 376,098-row walk-forward backtest outputs, primary data licences, betting market microstructure, and academic forecasting literature.

> Live VPS verification of gitignored ledgers and the 2026-12-21 feature rebuild is in [vps-addendum-2026-12-21.md](vps-addendum-2026-12-21.md). Finding 2 is confirmed live: `model_matches.csv` rebuilt 2026-12-21 06:40 UTC has 1,008,960 rows, 0 odds, and `market_fair_p1 = 0.50` on 100% of rows.

> [!CAUTION]
> **Executive Verdict: A genuine ATP betting edge is CONTRADICTED on the existing historical backtest and UNPROVEN in forward paper trading.** Do **not** deploy real capital. Do **not** rely on the existing 100-bet paper gate (`scripts/paper_gate_decision.py`). Multiple compounding data-engineering defects invalidate both historical backtests and live production scoring, and once historical match duplication is corrected, the current live filter (`prob 0.60–0.99`, `edge >= 0.10`, `odds 1.40–2.50`) loses **`-7.61% ± 4.74%` flat ROI** ($t = -3.15, p = 0.0016$) across $1,526$ unique ATP matches.

---

## A. Independent Verdict

### 1. Separating the Five Distinct Objectives

To evaluate whether Moneyball Tennis BetBot v2.0 possesses an executable advantage, five logically distinct propositions must be separated and tested independently:

| Level | Objective | Mathematical Requirement | Audited Status in v2.0 |
| :--- | :--- | :--- | :--- |
| **1. Winner Classification** | Predict match winners better than chance ($>50\%$). | $\Pr(\hat{Y} = Y) > 0.50$ | **Achieved (`63.01%` on ATP odds matches)** — economically irrelevant; ranking or Elo trivially achieves $63\%\text{–}65\%$. |
| **2. Probability Calibration** | Produce unconditionally well-calibrated probabilities. | $\mathbb{E}[Y \mid \hat{p} = p] = p$ | **Superficially achieved unconditionally** (`Slope = 1.045`, `Intercept = +0.006`), **catastrophically fails conditionally** when conditioned on market price ($\mathbb{E}[Y \mid \hat{p}=0.688, p_{\text{mkt}}=0.512] = 0.501$). |
| **3. True Informational Edge** | Beat the de-vigged market consensus in proper scoring rules (encompassing). | $\text{LogLoss}(\hat{p}) < \text{LogLoss}(p_{\text{mkt}})$ out-of-sample ($p < 0.05$) | **Contradicted.** Pure model LogLoss is **`0.6375`** vs No-Vig Market **`0.5877`** (Brier **`0.2236`** vs **`0.2021`**). Market-residual HistGB (`0.5903`) is also worse than pure market (`0.5869`). |
| **4. Price Obtainability** | Obtain the quoted value prices at prediction time (`06:30`) at meaningful stakes. | $O_{\text{exec}}(t_{\text{bet}}) \ge O_{\text{signal}}(t_{\text{pred}})$ | **Not testable historically** (historical data contains closing Bet365 prices without timestamps) and **distorted live** (live top-of-book includes pre-commission Betfair Exchange quotes with unverified depth). |
| **5. Net Economic Profitability** | Positive net return after vigorish, exchange commission, limits, voids, and account restrictions. | $\mathbb{E}\left[S_i \cdot (Y_i (O_i^{\text{net}} - 1) - (1 - Y_i))\right] > 0$ | **Contradicted historically (`-7.61%` ROI under live filters)** and **unproven live** (local SQLite/CSV ledger has `0` settled bets; 100-bet gate has only `7.6%` statistical power for a `+2%` ROI edge). Finding 14 is **testable on this VPS**: paper n=118, ROI +0.1643, gate `HOLD_FILTERS`. |

### 2. Why the Claimed Edge Is Contradicted / Unproven

1. **Historical edge is contradicted by direct audit of the repository's own backtest data:**
   - The headline metrics in `data/backtest/backtest_summary.json` (`Accuracy = 68.01%`, `Brier = 0.2034`, `best_filter ROI = +1.22%` on `1,206` bets) are statistical artifacts caused by **domain contamination** ($90.3\%$ of rows in `backtest_predictions.csv` are lower-tier ITF Futures and Challengers without betting odds) and **double-betting the exact same match** (`match_id` appears twice in `src/06_backtest.py` due to dual $(W,L)$ and $(L,W)$ rows).
   - Once deduplicated to one canonical evaluation per unique ATP match with betting odds, the cherry-picked `best_filter` drops to about **`-0.06%` ROI**, and **`-1.87%` ROI** when the live `[1.40, 2.50]` odds cap is applied.
   - Under the **current frozen live production filters** (`p in [0.60, 0.99], edge >= 0.10, odds in [1.40, 2.50]`), the model selects matches with mean predicted win probability **`68.8%`** where the market's fair probability is **`51.2%`**. Actual empirical win rate is about **`50.1%`**. When the model strongly disagrees with the betting market, **the betting market is right and the model is wrong**.
2. **Even after repairing the broken player-name join and isolating ATP Tour matches, the engineered features provide zero positive incremental predictive power beyond de-vigged bookmaker odds** (encompassing logit: market $z = +33.75$; rolling serve/return/H2H/rest indistinguishable from zero; blended Elo **negative** $z = -3.29$).
3. **What evidence would definitively disprove an edge:**
   - Failure of model probabilities to achieve a statistically significant reduction in out-of-sample Log Loss relative to Power/Shin de-vigged market odds at decision time.
   - Mean Closing Line Value $\overline{\text{CLV}} \le 0$ against Pinnacle closing no-vig probabilities or post-commission Betfair Exchange closing prices over $\ge 500$ forward-logged bets.

---

## B. Forensic Findings (Ranked by Edge-Invalidation Severity)

Every finding below was established by direct inspection of the repository code, git history, SQLite database, and CSV artifacts. Finding 14 is now measured on the VPS (see addendum).

### Summary Classification Matrix

| Rank | Subsystem | Finding | Classification |
| :--- | :--- | :--- | :--- |
| **1** | Entity Resolution & Merge | `First Last` vs `Last F.` name schism & `tourney_date` mismatch causes **0.00% odds join** on Sackmann rows and zeroes serve/return/BP/age/height/hand stats on odds-covered backtest rows. | **Verified** (VPS: 978,263 sackmann rows, 0 odds) |
| **2** | Feature Pipeline Regression | `_MASTER_KEEP_COLS` in `02_features.py` omits `best_odds_w/l` and `fair_prob_w/l`, silently wiping all odds and setting `market_fair_p1 = 0.50` on rebuild. | **Verified live** (2026-12-21 rebuild: 1,008,960 / 1,008,960 fair=0.50) |
| **3** | Live Surface & Tour Routing | The Odds API v4 has no `surface` field; `event.get("surface", "Hard")` scores clay/grass as Hard, and auto-discovery pulls WTA into an ATP-only model. | **Verified** |
| **4** | Predictive Edge vs Market | On odds-covered ATP matches, the model underperforms the no-vig market and loses under live filters (Winner's Curse / conditional miscalibration). | **Verified** (locked filter_edge n=2707, ROI −0.0992) |
| **5** | Backtest Accounting | Dual-orientation rows are never deduplicated in `06_backtest.py`, `filter_edge_report.py`, or `simulate_paper.py`. | **Verified** (model_matches exactly 2× match_id) |
| **6** | Backtest Reporting | `backtest_summary.json` reports accuracy/Brier across a pool where most rows lack odds, masking ATP-only performance. | **Potentially misleading**; current weekly file has **0 odds** |
| **7** | Live Inference State Lag | `build_player_state()` saves pre-match Elo and `shift(1)` rolling stats — omitting the outcome of the most recent match. `04_predict_value.py` never loads `surface_elo.pkl`. | **Verified** |
| **8** | Training & Calibration Leakage | `CalibratedClassifierCV(cv=3)` is non-chronological; `market_blend_weight` is selected on the test holdout. | **Verified** |
| **9** | Pool Contamination & Intra-Week Order | `atp_matches_*.csv` glob pools Amateur, ITF, Challengers, and ATP Tour with equal Elo $K=32$; dropping `round` / `match_num` randomizes intra-tournament order. | **Verified** |
| **10** | Market Execution & Exchange Commission | Live `upcoming.csv` takes raw top-of-book including `betfair_ex_eu` without deducting 2%–5% commission; historical backtests use closing odds unavailable at 06:30. | **Verified** |
| **11** | Retirement & Walkover Settlement | `07_auto_settle.py` grades retirements by set count; `settle_historical.py` cannot void W/O or 1st-set RET because `score`/`Comment` are dropped. | **Verified** |
| **12** | Value Filter & 100-Bet Gate Power | Grid-swept filters overfit; $N=100$ paper bets has ~7.6% power for a +2% ROI edge. | **Incorrect** (as proof of edge) |
| **13** | Operational Ledger Integrity | Duplicate consecutive-day bets; 5-day expire deletes unmatched opens; reports read CSV snapshots; paper ledger is not in SQLite. | **Verified** |
| **14** | Remote VPS Paper Ledger | Audit local clone had 0 settled bets. | **Measured here:** 118 settled 1u, +19.39u, `HOLD_FILTERS` |

### Detailed Evidence for Critical Findings

#### Finding 1 — Complete Player-Identity & Date Schism — **Verified**
`01_data_pull.py` builds `join_key = match_key(match_date, winner_name, loser_name)` using `clean_player_name()`. Sackmann records full names (`"Carlos Alcaraz"` → `"carlos alcaraz"`) and sets `match_date` to `tourney_date` (Monday of the week). Kaggle / tennis-data.co.uk record `"Alcaraz C."` → `"alcaraz c"` and exact calendar dates. On this VPS master: 978,263 sackmann rows with 0 odds; 69,098 kaggle rows carry 100% of `best_odds_w`.

#### Finding 2 — Silent Odds-Wiping Regression in `_MASTER_KEEP_COLS` — **Verified live**
`01_data_pull.py` writes `best_odds_w`, `best_odds_l`, `fair_prob_w`, `fair_prob_l`. Commit `3c12705` restricted `02_features.py` `_MASTER_KEEP_COLS` to `w_odds` / `p1_odds`, which **do not exist** on `master_matches.csv`. The 2026-12-21 06:40 UTC rebuild therefore set `p1_odds = NaN` and filled `market_fair_p1 = 0.50` on every row. Sunday 2026-12-20 `training_metrics.json`: `market_accuracy = 0.50`, `market_log_loss = 0.693`. `_ensure_odds()` in `06_backtest.py` saw the all-NaN `p1_odds` **column** and skipped re-merging.

#### Finding 3 — Hardcoded `"Hard"` Surface & WTA Contamination — **Verified**
`01_data_pull.py` used `event.get("surface", "Hard")`. Odds API v4 has no surface attribute. WTA keys are discovered and scored with ATP `DEFAULT_STATE` zeros.

#### Finding 5 & 6 — Dual-Row Double-Betting & Non-Odds Dilution — **Verified**
`02_features.py` emits `(w,l,target=1)` and `(l,w,target=0)`. `06_backtest.build_decisions()` does not drop duplicate `match_id`. Live `model_matches` is exactly 2× (504,480 unique ids). Weekly `backtest_predictions` 438,604 = 2 × 219,302 with **zero** odds.

#### Finding 7 — Off-By-One Match State Lag — **Verified**
`long_df` stores `pre_surface_elo` and `shift(1)` rolling windows. `build_player_state()` takes `.tail(1)` of those pre-match columns. `04_predict_value.py` never loads `models/surface_elo.pkl`.

#### Finding 11 — Retirement / Walkover Settlement — **Verified**
`_winner_from_event` sorts set counts descending. A player who won set 1 and retired in set 2 is graded the winner. `01_data_pull.py` drops the `score` string, so historical settle cannot void W/O or 1st-set RET.

---

## C–H. Data, statistics, protocol, gates, and v2.1 spec

The following is the remainder of the 2026-12-21 forensic report: provenance, de-vigging, literature, experimental protocol, acceptance gates, P0–P2 fixes, and the v2.1 storage/model spec.

### Provenance conclusion

No free dataset currently stored in this repository contains **point-in-time morning (`06:30`) odds** or **obtainable stake sizes**. Historical files contain single-bookmaker closing prices (`kaggle:atp_tennis.csv`). A legitimate economic backtest requires Odds API historical snapshots or Betfair Historical Advanced/Pro at $t_{\text{decision}}$ and $t_{\text{close}}$, with Pinnacle isolated and exchange commission deducted.

Sackmann / TML are CC BY-NC-SA / non-commercial research. Official ATP scraping is prohibited without a feed licence.

### De-vigging (audit replication, $N = 26,885$ ATP 2015–2026)

Mean overround 5.93%. Blind favorite ROI −5.01%; blind underdog ROI −10.17%. Proportional `remove_vig_two_way` calibration slope **1.0895** (inflates dogs, deflates favorites). Additive / 2-way Shin slope **1.0092**, Diebold-Mariano vs proportional $t \approx -3.66$. Fair probability must not be derived from a synthetic cross-book best-price pair.

### Literature (retained)

Kovalchik (2016) JQAS; McHale & Morton (2011) IJF; Gorgi, Koopman & Lit (2019) JRSS A; Ingram (2019) JQAS; Angelini, Candila & De Angelis (2022) EJOR; Hubáček, Šourek & Železný (2019) IJF; Shin (1992, 1993); Clarke, Kovalchik & Ingram (2017); Kaunitz, Zhong & Kreiner (2017); White (2000); Hansen (2005); Diebold & Mariano (1995); Bailey & López de Prado (2014); Baker & McHale (2013).

### Clean ATP encompassing (audit, $N = 22,826$ then 15,852 walk-forward 2018–2024)

Power no-vig market LogLoss **0.58942**. Market-residual logit **0.58929** (DM $t = -0.64$, $p = 0.52$). Adding H2H + rest **degrades**. Elo partial coefficient **negative**. Drop GBDT as primary probability estimator. Challengers: WElo, opponent-adjusted serve/return Markov, L2 market-residual logit with offset sharp market and no intercept.

### Five-stage gate (do not skip)

1. Data credibility / point-in-time audit  
2. Predictive advantage vs sharp market (nested walk-forward)  
3. Economic advantage at obtainable prices  
4. Independent hash-verified replication  
5. Forward paper / micro-stake with CLV  

Canonical `atp_player_id`, one row per match, tour-tier separation, $t_{\text{completed}} < t_{\text{pred}}$, inner chronological validation, frozen 2025–2026 holdout opened once.

### Value-filter critique

`edge = p_hat - p_fair` ignores $1/O$. `MIN_EDGE = 0.10` is an adverse-selection filter. `N = 100` has ~7.6% power for +2% ROI at odds 1.90. CLV reduces required $N$ to hundreds, not 15,000 binary bets. Use Diebold-Mariano, encompassing logit, tournament-week block bootstrap, Hansen SPA. Do not transfer Deflated Sharpe uncritically to irregular binary bets.

### Independent acceptance gates (pre-register; fail any one = no real money)

| Gate | ACCEPT | REJECT |
| :--- | :--- | :--- |
| 1. Predictive skill $N \ge 3000$ | $\Delta$LogLoss $< 0$, DM $p < 0.025$, encompassing $\beta_{\text{model}} > 0$, slope in [0.92, 1.08] | $\Delta$LogLoss $\ge 0$ or $\beta_{\text{model}} \le 0$ |
| 2. Multiple-testing | Hansen SPA $p < 0.05$, single rule on holdout | $p_{\text{SPA}} \ge 0.10$ |
| 3. CLV $N \ge 500$ | mean CLV $\ge +1.0\%$, 95% block-bootstrap LB $> +0.2\%$ | 95% UB $\le 0\%$ on $N \ge 300$ |
| 4. Net ROI | positive on walk-forward **and** holdout, LB $> 0\%$ | 95% UB $< 0\%$ on sharp prices |
| 5. Forward ledger | 100% SHA-256 reconciliation over $\ge 500$ bets / 12 weeks | retroactive mutation, silent expire, negative CLV |

### Prioritized improvements (execute in order; no dashboard bloat)

1. **P0** — Canonical `atp_player_id`, tour-tier split, restore `_MASTER_KEEP_COLS` odds, ingest tennis-data.co.uk `PSW`/`PSL`/`Comment`, drop Kaggle as primary odds.
2. **P0** — Sport-key → `(tour, surface, indoor, best_of)` table; block WTA/doubles; one row per `match_uid`.
3. **P0** — Post-match player state (include last completed match).
4. **P1** — Power/Shin on Pinnacle (or Betfair mid net of commission); L2 anti-symmetric market-residual logit; retire GBDT as primary.
5. **P1** — Closing odds / CLV; bookmaker-specific W/O and RET rules; quarantine unmatched opens instead of 5-day delete.
6. **P2** — DuckDB + Parquet, Pandera contracts, pytest anti-symmetry / no-lookahead / retirement matrix. No MLflow/DVC server.

### v2.1 minimal validation edition (spec summary)

ATP Tour main-draw singles only. Parquet warehouse: players, aliases, tournaments, one-row matches, point-in-time odds snapshots. SQLite ledger: predictions (`predicted_at < commence_time`), closing snapshots, flat 1u paper orders, settlements with CLV. Features: WElo, opponent-adjusted serve/return Markov, 72h workload, layoff flag. Decision: $\tau_{\text{EV}} \approx 0.02$ net of commission/slippage, no 0.60/0.10 clips. Tests: antisymmetry, no lookahead, post-match freshness, de-vig bounds, retirement matrix.

---

## Primary references

1. Kovalchik, S. A. (2016). *Searching for the GOAT of tennis win prediction.* JQAS, 12(3), 127–138.
2. Clarke, S., Kovalchik, S., & Ingram, M. (2017). *Adjusting bookmaker's odds to allow for overround.* AJSS, 5(6), 45–49.
3. Shin, H. S. (1992, 1993). Favourite-longshot / insider trading. *Economic Journal.*
4. McHale, I., & Morton, A. (2011). Bradley-Terry tennis forecasting. *IJF* 27(2), 619–630.
5. Gorgi, P., Koopman, S. J., & Lit, R. (2019). High-dimensional dynamic tennis model. *JRSS A* 182(4), 1393–1409.
6. Ingram, M. (2019). Point-based Bayesian hierarchical tennis model. *JQAS* 15(4), 313–325.
7. Angelini, G., Candila, V., & De Angelis, L. (2022). Weighted Elo. *EJOR* 297(1), 120–132.
8. Hubáček, O., Šourek, G., & Železný, F. (2019). Exploiting sports-betting markets. *IJF* 35(2), 783–796.
9. Kaunitz, L., Zhong, S., & Kreiner, J. (2017). arXiv:1710.02824.
10. White, H. (2000). Reality check for data snooping. *Econometrica* 68(5), 1097–1126.
11. Hansen, P. R. (2005). Superior predictive ability. *JBES* 23(4), 365–380.
12. Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *JBES* 13(3), 253–263.
13. Bailey, D. H., & López de Prado, M. (2014). Deflated Sharpe ratio. *JPM* 40(5), 94–107.
14. Baker, R. D., & McHale, I. G. (2013). Optimal betting under parameter uncertainty. *Decision Analysis* 10(3), 189–199.

The submitted long-form report (full tables, mermaid graphs, and v2.1 column lists) is the source for this file. Path references were rewritten from local `file:///e:/Github/...` links to repo-relative paths.
