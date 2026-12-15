# Notebook results snapshot

These seven CSVs came from the Mac Mini's evaluation of BTC-USD and ETH-USD
through December 14, 2026 at approximately 12:00 UTC (444 recorded hours per product).
The snapshot includes aggregate statistics only. The raw market data and
prediction Parquet files remain on the recorder.

| File | Contents |
|---|---|
| `data_summary.csv` | Recording coverage and market counts |
| `feature_ic.csv` | Feature correlations with future returns |
| `model_metrics.csv` | Later-block model scores by product and horizon |
| `cost_trades.csv` | Gross and modeled net outcomes for each tested setting |
| `cost_fee_grid.csv` | Fee scenarios for the highest-gross setting per horizon |
| `daily_stability.csv` | Daily scores from later-block model predictions |
| `fixed_holdout_daily.csv` | Daily scores for the predeclared imbalance rule |

`notebooks/project_walkthrough.ipynb` uses the Mac Mini's current `results/`
files when they exist and falls back to this snapshot elsewhere. The notebook
labels the source it selected.
