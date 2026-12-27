# Tennis paper trade / accuracy tracking

**Archived 28 December 2026.** Paper trading is stopped. This page documents the filters that were live. Gate 1 rejected a market-residual challenger versus the no-vig market; see [`research/`](../research/).

## Filters (live defaults in `config.py`)

Paper-stage value filters after residual/edge research. **Not final / not min-maxed** — re-evaluate after ~100+ settled unit bets.

| Setting | Default | Env |
|---------|---------|-----|
| `min_value_prob` | **0.60** | `MIN_VALUE_PROB` |
| `max_value_prob` | **0.99** | `MAX_VALUE_PROB` |
| `min_edge` | **0.10** | `MIN_EDGE` |
| `min_bet_odds` / `max_bet_odds` | **1.40 – 2.50** | `MIN_BET_ODDS` / `MAX_BET_ODDS` |
| `enable_parlays` | **false** | `ENABLE_PARLAYS` |
| `kelly_fraction` | 0.10 | `KELLY_FRACTION` |
| `paper_unit_stake` | 1.0 | `PAPER_UNIT_STAKE` |

## Settlement

1. Odds API scores (`daysFrom` capped at **3** — API returns 422 above that) for recent events. Score pulls use open-bet sport keys, or pending `prediction_history` rows whose `commence_time` is within those 3 days. Older pending keys do not trigger pulls.  
2. **Historical** match to `master_matches` for older singles (`src/settle_historical.py`) and for pending ATP `prediction_history` rows (WTA stays pending: master is ATP-only).  
3. Expire stale unresolvable opens / parlays (void) after **5 days** by default (`--expire-days`)

Morning pipeline registers open bets **before** expire-open so bankroll is not wiped first.

```bash
cd /path/to/moneyball-tennis-bets   # or your install path
./venv/bin/python src/settle_historical.py --apply-bankroll --expire-days 14
./venv/bin/python src/07_auto_settle.py --days-from 3
./venv/bin/python src/05_bankroll.py
```

## Ledgers

- **Kelly bankroll** (`bankroll.csv` / SQLite) — variable stake  
- **Paper unit ledger** (`data/paper_ledger.csv`) — flat 1u singles; **primary ROI signal**

## Reports

```bash
./venv/bin/python scripts/accuracy_pnl_report.py
./venv/bin/python scripts/accuracy_pnl_report.py --json
./venv/bin/python scripts/weekly_roi_report.py --print-only
```

### Filter / calibration / ROI grid

```bash
# Uses data/backtest/backtest_predictions.csv (re-run 06_backtest.py if missing/stale)
./venv/bin/python scripts/filter_edge_report.py --calibrate
# Outputs under data/backtest/filter_edge/
```

### Market-residual model path

Training (`src/03_train.py`) can use market-fair features, isotonic calibration, and market blend. Live scoring in `04_predict_value.py` applies the same path when artifacts exist.

```bash
./venv/bin/python scripts/market_residual_backtest.py
./venv/bin/python scripts/simulate_paper.py \
  --predictions data/backtest/market_residual_predictions.csv \
  --preset live --label residual_live_filter
```

### Historical paper simulation

```bash
./venv/bin/python scripts/simulate_paper.py --preset live --label live_hist
# Outputs: data/backtest/paper_sims/<label>_*.{csv,json}
```

## Weekly ROI timer

If installed: `moneyball-weekly-roi.timer` (Mondays ~09:30). Units: `deploy/systemd/moneyball-weekly-roi.{service,timer}`.

## Success criteria (before real-money min-max)

- ≥ **100** settled paper unit bets  
- Paper ROI ≥ 0 after juice on a held-out / recent window  
- Multi-week calendar (not one tournament only)  
- Then grid edge / prob / odds bands — do not retune weekly on n &lt; 50  
