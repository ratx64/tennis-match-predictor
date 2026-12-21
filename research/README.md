# Independent research (2026-12-21)

Adversarial forensic audit of Moneyball Tennis BetBot v2.0. Not a product spec and not a filter retune.

| File | What |
|---|---|
| [independent-audit-2026-12-21.md](independent-audit-2026-12-21.md) | Full forensic report (code, literature, gates, v2.1 spec) |
| [vps-addendum-2026-12-21.md](vps-addendum-2026-12-21.md) | Live measurements on vmi3162259 that the audit could not see (gitignored ledgers) |
| [audit_metrics_2026-12-21.json](audit_metrics_2026-12-21.json) | Frozen numbers from this host at HEAD `b8530bc` |

Code SHA at audit: `b8530bc`.

**Headline:** a genuine ATP betting edge is contradicted on the locked live-filter backtest and unproven in paper. On this VPS, Finding 2 is live: the 2026-12-21 06:40 UTC feature rebuild wrote `market_fair_p1 = 0.50` on **100%** of `model_matches.csv` (1,008,960 rows, 0 odds). Sunday's train therefore fitted against a constant market prior (`market_accuracy = 0.50`). Do not deploy real capital. Do not retune live filters.
