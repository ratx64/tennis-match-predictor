# Tennis paper trade / accuracy tracking

## Filters (tightened)

After a full threshold sweep where **all** loose filters had negative flat ROI:

| Setting | Value |
|---------|-------|
| `min_value_prob` | **0.65** |
| `max_value_prob` | 0.75 |
| `min_edge` | **0.08** |
| `min_bet_odds` / `max_bet_odds` | **1.40 – 2.50** |
| `enable_parlays` | **false** |
| `kelly_fraction` | 0.10 (smaller live stakes) |

Override via env (`MIN_VALUE_PROB`, `MIN_EDGE`, `ENABLE_PARLAYS`, etc.).

## Settlement

1. Odds API scores (`daysFrom` ≈ 3) for recent events  
2. **Historical** match to `master_matches` for older singles  
3. Expire stale unresolvable opens / parlays (void)

```bash
cd /opt/moneyball-tennis-bets
./venv/bin/python src/settle_historical.py --apply-bankroll --expire-days 14
./venv/bin/python src/07_auto_settle.py --days-from 3
./venv/bin/python src/05_bankroll.py
```

## Ledgers

- **Kelly bankroll** (`bankroll.csv`) — variable stake  
- **Paper unit ledger** (`data/paper_ledger.csv`) — flat 1u singles; primary ROI signal  

## Report

```bash
./venv/bin/python scripts/accuracy_pnl_report.py
./venv/bin/python scripts/accuracy_pnl_report.py --json
```

### Filter / calibration / ROI grid (edge research)

```bash
# Uses data/backtest/backtest_predictions.csv (re-run 06_backtest.py if missing/stale)
./venv/bin/python scripts/filter_edge_report.py --calibrate
# Outputs under data/backtest/filter_edge/
#   calibration.csv  roi_grid.csv  segments_live_filter.csv  summary.json
```

### Market-residual model (accuracy + beat the market)

Training (`src/03_train.py`) now:
- Adds `market_fair_p1` (de-vig book prior) as a feature
- Fits **isotonic** calibration
- Optionally blends with market (auto-tuned on holdout Brier)
- Live scoring in `04_predict_value.py` applies the same path

Walk-forward on **odds-covered** history only:
```bash
./venv/bin/python scripts/market_residual_backtest.py
# → data/backtest/market_residual_predictions.csv
./venv/bin/python scripts/simulate_paper.py \
  --predictions data/backtest/market_residual_predictions.csv \
  --preset live --label residual_live_filter
./venv/bin/python scripts/filter_edge_report.py \
  --predictions data/backtest/market_residual_predictions.csv --calibrate
```

### Historical paper simulation (fast — past settled matches)

```bash
# Current live filter over full history
./venv/bin/python scripts/simulate_paper.py --preset live --label live_hist

# Date window + custom gates
./venv/bin/python scripts/simulate_paper.py \
  --from 2024-01-01 --to 2026-08-01 \
  --prob-min 0.70 --prob-max 0.80 --edge-min 0.04 \
  --odds-min 1.4 --odds-max 2.5 --label probe_a

# Outputs: data/backtest/paper_sims/<label>_ledger.csv
#          data/backtest/paper_sims/<label>_equity.csv
#          data/backtest/paper_sims/<label>_summary.json
```

Weekly Telegram/email (timer Mon 09:30; refreshes filter report):

```bash
./venv/bin/python scripts/weekly_roi_report.py --print-only
systemctl status moneyball-weekly-roi.timer
```

## Success criteria

- ≥ **100** paper unit settled singles  
- Paper ROI **> 0**  
- Prefer grid cells with **roi_ci_lo > 0** on walk-forward  
- Maintain for **4–8 weeks** before scaling stakes or paid distribution  

