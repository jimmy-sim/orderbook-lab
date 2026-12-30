# Could I spot a bad fill before quoting?

I tried to skip orders likely to fill just before the price moved against me. Quoting less often can save fees, so I compared my [filter](../orderbook/avoidance.py) with submitting the same number of quotes at random each day.

## Results

I assumed each order joined the back of the displayed queue. Returns below are basis points per original opportunity. Orders I skipped or that never filled contributed zero.

| Market | Kept | Quote all | Random | Filter | Filter − random | Dates ahead of random |
|---|---:|---:|---:|---:|---:|---:|
| BTC | 78.0% | −1.562 | −1.220 | −1.241 | −0.021 | 4/18 |
| ETH | 66.5% | −1.167 | −0.728 | −0.640 | +0.088 | 18/18 |

![Daily differences in net return between filtered and random quotes](figures/avoidance_daily.png)

The ETH model’s test AUC was 0.503, close to the 0.5 expected for random rankings. Yet the filter beat random selection on every date. It filled 68,860 orders, about 8,334 fewer than expected at random. At 5 basis points per exit, the fees saved accounted for 0.064 of the 0.088 basis point improvement, or 73%.

For BTC the filter produced about 3,386 extra fills. The extra fees outweighed a small gain before costs. Both filtered policies [lost money every day](../examples/demo_results/avoidance_daily.csv).

## What I fit

I used the [passive replay](passive.md) with orders on the side showing more size. I trained a standardized logistic regression for each market on simulated fills whose entire two-second window ended before December 1, 2026 at 12:00 UTC. A negative one-second markout counted as adverse. Unfilled orders had no training label.

I scored all earlier opportunities, including misses. I froze the model and the 75th percentile of those scores, then skipped quotes above that threshold after the cutoff. As the market changed, the share skipped could differ from 25%. I used identical decisions for the front and through queue assumptions.

| Predictor | Measurement at submission |
|---|---|
| `imbalance_abs` | Absolute difference in best bid and ask sizes divided by their sum |
| `log_depth` | Natural logarithm of their total size |
| `log1p_spread_bps` | Natural logarithm of one plus the spread in basis points |
| `signed_move_1s` | Trailing one-second log return in basis points, with the sign reversed for an ask |
| `volatility_1s` | Sample standard deviation of the last ten 100 ms log returns in basis points |
| `missing_history` | One if the trailing second is incomplete, contains an invalid quote or crosses a resync |

The two trailing measures default to zero when history is unavailable. The indicator distinguishes that case from an unchanged midpoint. Each UTC date starts with fresh history. A later fill, its timing and its exit price are never predictors.

## Why I counted opportunities

If a filter keeps 60 of 100 quotes, a random selection earns 60% of the day’s total in expectation. Suppose the full set lost 100 basis points and the kept quotes lost 50. The filter beats the random expectation of −60 by 0.10 basis points per opportunity. It still loses 0.50 per opportunity.

I compared three groups in the [summary](../examples/demo_results/avoidance_summary.csv). The kept and skipped groups partition the full set of aligned quotes. The skipped group reports what those orders would have earned in the replay.

| Measure | Denominator |
|---|---|
| Quote share | All eligible opportunities |
| Fill rate | Quotes in that group |
| Adverse share, mean markout and net return per fill | Filled quotes in that group |
| Net return per quote | All quotes in that group, including misses |
| Net return per opportunity | All eligible opportunities, including skips and misses |

I charged zero to enter and 5 basis points to exit each filled order. For `lift_net_bps` I summed the differences from the daily random expectations, then divided by total opportunities. The `lift_before_fees_bps` column repeats that comparison without fees.

The risk score estimates adverse movement conditional on a fill. A filter can also change fill frequency and the size of losses. I had already studied these dates in the passive replay, so the comparison is exploratory.

[Model diagnostics](../examples/demo_results/avoidance_models.csv) · [Research notes](research.md)
