# Notebook results snapshot

These seven CSVs summarize the evaluation run on a MacBook Air using BTC-USD
and ETH-USD data recorded on a Mac Mini through December 18, 2026 at 23:00 UTC
(about 548 recorded hours per market). The snapshot contains aggregate
statistics only. Raw market data and individual predictions stay local.

| File | Contents |
|---|---|
| `data_summary.csv` | Recording coverage and market counts |
| `feature_ic.csv` | Feature correlations with future returns |
| `model_metrics.csv` | Later-block model scores by product and horizon |
| `cost_trades.csv` | Gross and modeled net outcomes for each tested setting |
| `cost_fee_grid.csv` | Fee scenarios for the highest-gross setting per horizon |
| `daily_stability.csv` | Daily scores from later-block model predictions |
| `fixed_holdout_daily.csv` | Daily scores for the predeclared imbalance rule |

`notebooks/project_walkthrough.ipynb` uses local `results/`
files when they exist and falls back to this snapshot elsewhere. The notebook
labels the source it selected.
