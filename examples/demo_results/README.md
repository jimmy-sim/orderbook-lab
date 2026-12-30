# Saved results

I recorded BTC-USD and ETH-USD on Coinbase from November 24 to December 18, 2026. These 23 tables contain aggregate results. Rebuilding the models and individual fills requires the [local recordings](../../docs/running.md).

The [notebook](../../notebooks/project_walkthrough.ipynb) prints the source it uses for each study. It checks for local reports in `results/` separately for Phase 1, Phases 2–3 and Phases 4–5. Missing groups fall back to this snapshot. The written findings refer to this snapshot throughout.

| File | Contents |
|---|---|
| `data_summary.csv` | Book coverage and counts of trades matched to snapshot bins |
| `feature_ic.csv` | Feature correlations with future returns |
| `model_metrics.csv` | Later-block model scores by product and horizon |
| `cost_trades.csv` | Gross and modeled net outcomes for each tested setting |
| `cost_fee_grid.csv` | Fee scenarios for the highest-gross setting per horizon |
| `daily_stability.csv` | Daily scores from later-block model predictions |
| `fixed_holdout_daily.csv` | Daily scores for the fixed imbalance rule |
| `regime_thresholds.csv` | Depth and volatility boundaries from the pre-cutoff sample |
| `regime_daily.csv` | Daily imbalance scores by depth, volatility or UTC window |
| `regime_summary.csv` | Median daily scores and coverage by group |
| `interaction_cells.csv` | Daily scores for each observed combination of depth and volatility |
| `interaction_daily.csv` | Same-day differences between depth groups and between volatility bands |
| `interaction_summary.csv` | Median differences and counts with and without a one-hour coverage requirement |
| `regime_costs_daily.csv` | Daily trade counts, costs and returns by entry condition |
| `regime_costs_summary.csv` | Trade-weighted returns and daily comparisons with the corresponding baseline |
| `regime_costs_fees.csv` | Returns for each group across six taker fee scenarios |
| `passive_coverage.csv` | Eligible opportunities and reasons for exclusion by market and UTC date |
| `passive_daily.csv` | Daily simulated fills, signed price moves and spread costs by policy and queue |
| `passive_summary.csv` | Pooled fill rates, adverse shares and returns before fees |
| `passive_fees.csv` | Net returns per fill and per quote across six fee scenarios |
| `avoidance_daily.csv` | Daily outcomes for all, kept and skipped quotes with expected random returns |
| `avoidance_summary.csv` | Pooled filter results, including returns per original opportunity |
| `avoidance_models.csv` | Training and test counts, risk cutoffs, standardized coefficients and test AUC |

The depth, interaction and trading studies exported identical thresholds. I kept one copy in `regime_thresholds.csv`. The net columns in `cost_trades.csv` use the reference scenario in [costs.py](../../orderbook/costs.py). The [README](../../README.md) example recomputes returns from gross and spread using a fee of 5 basis points per side.
