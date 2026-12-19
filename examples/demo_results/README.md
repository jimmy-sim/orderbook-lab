# Notebook results snapshot

These 16 CSVs summarize three studies run on a MacBook Air using BTC-USD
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
| `regime_thresholds.csv` | Depth and volatility boundaries from the pre-cutoff sample |
| `regime_daily.csv` | Daily imbalance scores by depth, volatility or UTC window |
| `regime_summary.csv` | Median daily scores and coverage by group |
| `interaction_cells.csv` | Daily scores for each observed combination of depth and volatility |
| `interaction_daily.csv` | Same-day differences between depth groups and between volatility bands |
| `interaction_summary.csv` | Median differences and counts with and without a one-hour coverage requirement |
| `regime_costs_daily.csv` | Daily trade counts, costs and returns by entry condition |
| `regime_costs_summary.csv` | Trade-weighted returns and daily comparisons with the corresponding baseline |
| `regime_costs_fees.csv` | Returns for each group across six taker fee scenarios |

All three regime exports used identical thresholds. This snapshot stores one
copy in `regime_thresholds.csv`. The thresholds use data before December 1,
2026 at 12:00 UTC. The comparisons use later observations.

The [notebook](../../notebooks/project_walkthrough.ipynb) identifies the
source for Phase 1 separately. For Phases 2 and 3 it reads the nine tables
above from local `results/` only when all nine are present. Otherwise it
uses this entire set. It recomputes the summaries from daily aggregates
and checks them against the exported tables.

The [reproduction instructions](../../README.md#reproduce-the-analysis)
describe how to generate the tables from the original recordings.
