# Adverse selection before a passive order

**Hypothesis.** When a quote fills, information at submission helps predict whether the midpoint will move against that position during the second after the fill. Skipping high-risk quotes may reduce those adverse moves. Profitability is a separate test.

## Design

The [Phase 4 replay](passive.md) supplies the schedule, coverage checks, trade matching and exit prices. The aligned policy bids when bid size is larger and offers when ask size is larger. The primary queue model puts the order behind the displayed size. Front and through are sensitivity checks using identical quote decisions.

1. **Define the sample.** Use one opportunity every two seconds. Training requires the entire two-second replay window to end strictly before December 1, 2026 at 12:00 UTC. Evaluation requires submission strictly after that cutoff. The book and trade continuity checks are retrospective quality checks shared by all comparisons.
2. **Estimate risk separately for BTC and ETH.** Fit a standardized logistic regression on earlier aligned fills under the displayed queue assumption. A negative one-second markout is adverse. Flat and favorable moves count as non-adverse. Unfilled quotes have no markout and contribute no training label.
3. **Set a threshold.** Score all eligible earlier quotes, including unfilled ones. Use the 75th percentile of those scores as the cutoff. On later dates, skip scores strictly above the cutoff. The share skipped can change with market conditions. Neither model weights nor the cutoff are updated during evaluation.
4. **Compare on later dates.** Evaluate all eligible quotes, the retained subset and the hypothetical outcome of the skipped subset. The random benchmark takes the expected result of choosing the same number of submissions uniformly on each UTC date. It requires no random seed.

## What the model can see

| Predictor | Measurement at submission |
|---|---|
| `imbalance_abs` | Absolute difference in best bid and ask sizes divided by their sum |
| `log_depth` | Natural logarithm of their total size |
| `log1p_spread_bps` | Natural logarithm of one plus the spread in basis points |
| `signed_move_1s` | Trailing one-second log return in basis points, with the sign reversed for an ask |
| `volatility_1s` | Sample standard deviation of the last ten 100 ms log returns in basis points |
| `missing_history` | One if the trailing second is incomplete, contains an invalid quote or crosses a resync |

The two trailing measures default to zero when history is unavailable. The indicator distinguishes that case from an unchanged midpoint. Each UTC date starts with fresh history. A later fill, its timing and its exit price are never predictors.

## Reading the export

`avoidance_models.csv` contains training and test counts, the threshold, standardized logistic coefficients and test AUC among displayed-queue fills. An AUC of 0.5 corresponds to random ranking. AUC is undefined if the test fills contain fewer than two classes.

`avoidance_daily.csv` and `avoidance_summary.csv` show each market, queue assumption and group. **All** is the Phase 4 aligned baseline for the evaluation period. **Kept** is the proposed policy. **Skipped** shows what the rejected orders would have earned in the replay. The last two groups partition the first.

| Measure | Denominator |
|---|---|
| Quote share | All eligible opportunities |
| Fill rate | Quotes in that group |
| Adverse share, mean markout and net return per fill | Filled quotes in that group |
| Net return per quote | All quotes in that group, including misses |
| Net return per opportunity | All eligible opportunities, including skips and misses |

The model charges 0 bps to enter and 5 bps to exit each filled order. Unfilled and skipped orders earn zero under the proposed policy. A group with no fills has no per-fill mean. Pooled returns use total counts across dates.

For example, if a day has 100 opportunities and the filter keeps 60, random selection earns 60% of the all-quote total in expectation. If all quotes lost 100 bps in total and the kept quotes lost 50, the filter beats the random expectation of −60 by 0.10 bps per opportunity. It still loses 0.50 bps per opportunity.

`lift_net_bps` is the difference from that count-matched expectation, summed across dates and divided by total opportunities. `lift_before_fees_bps` repeats the comparison with zero fees. The chart shows the primary queue model. It compares the adverse share and markout of actual simulated fills alongside net returns per opportunity.

## Limits

The model estimates adverse price movement conditional on a simulated fill. Fill probability and the size of losses can also change after filtering. A lower adverse share alone cannot establish better execution. Queue position, latency and cancellations remain uncertain. Phase 4 already examined these evaluation dates, so new recordings would be needed for independent confirmation.
