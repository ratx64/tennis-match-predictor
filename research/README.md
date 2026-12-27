# Independent research (2026-12-21)

Adversarial forensic audit of Moneyball Tennis BetBot v2.0. Not a product spec and not a filter retune. The project was **archived 28 December 2026** on the basis of Gate 1 REJECT plus the locked live-filter backtest.

| File | What |
|---|---|
| [independent-audit-2026-12-21.md](independent-audit-2026-12-21.md) | Full forensic report (code, literature, gates, v2.1 spec) |
| [vps-addendum-2026-12-21.md](vps-addendum-2026-12-21.md) | Live measurements on the production host that the audit could not see (gitignored ledgers) |
| [audit_metrics_2026-12-21.json](audit_metrics_2026-12-21.json) | Frozen numbers from this host at HEAD `b8530bc` |
| [gate1-walkforward-2026-12-22.md](gate1-walkforward-2026-12-22.md) | P1 Gate 1: L2 market-residual logit vs Power no-vig market |
| [gate1_metrics_2026-12-22.json](gate1_metrics_2026-12-22.json) | Nested walk-forward + holdout numbers |

Code SHA at audit: `b8530bc`. Gate 1 run: `5344064`.

**Headline:** a genuine ATP betting edge is contradicted on the locked live-filter backtest and unproven in paper. **Gate 1 REJECT** on combined 2021–2026 OOS (`N=10,538`, ΔLogLoss `−0.00002`, DM `p=0.46`). Nested windows chose λ=`1000` or pure market in 43/48 folds. Do not deploy real capital. Do not retune live filters. Do not swap production XGBoost.
