# What the order book told me

I started with the quantity waiting at the two best prices on Coinbase. If there are 8 BTC at the bid and 2 BTC at the ask, the imbalance is (8 − 2) / (8 + 2) = 0.6. The smaller queue could disappear first. Either side can also cancel an order, so I checked what actually happened to the midpoint over the next second.

![Mean one-second mid-price return by imbalance for BTC and ETH](figures/signal.png)

I sorted each market’s observations by imbalance and split them into ten groups. Each point shows the average imbalance and one-second return for a group. To see how useful the signal was, I tested forecasts on later data and then simulated trades.

## 1. What could I predict?

I [recorded](../recorder.py) trades and the first ten price levels on each side from November 24 to December 18, 2026. The [coverage estimate](../examples/demo_results/data_summary.csv) counts 100 ms per snapshot. That gives about 548 hours per market over 598 elapsed hours.

I split each market into five consecutive blocks of observations. For each of the last four blocks I [fit models](../orderbook/evaluate.py) on earlier data and left a 120-second gap before the test block. The longest forecast was 60 seconds. Randomly splitting rows would put many overlapping returns on opposite sides of the split.

The [logistic model](../examples/demo_results/model_metrics.csv) estimated direction from imbalance, spread, recent trades and other features. I measured how well its scores ranked future midpoint returns using Spearman correlation, or rank IC.

| Seconds ahead | 1 | 5 | 30 | 60 |
|---|---:|---:|---:|---:|
| BTC rank IC | 0.299 | 0.186 | 0.083 | 0.060 |
| ETH rank IC | 0.107 | 0.069 | 0.035 | 0.027 |

At one second, a BTC model using imbalance alone scored 0.288. Boosted trees scored 0.301. The logistic model called 67.5% of BTC moves correctly when the forecast and move were both nonzero. The midpoint stayed flat in 37.1% of observations.

The [feature code](../orderbook/features.py) counts observations within each segment. A logged book resync or a gap longer than one second starts a new segment. A shorter interruption can stretch a nominal one-second return beyond one second. I required consecutive ticks in the later market condition studies.

### What changed as I collected more data?

| Snapshot | Hours per market, approx. | BTC 1 s IC | ETH 1 s IC | Best BTC gross return per trade |
|---|---:|---:|---:|---:|
| [Nov 28](https://github.com/jimmy-sim/orderbook-lab/tree/06e3df04aa8975605c82d07070f9beef67691f1e/examples/demo_results) | 98 | 0.349 | 0.117 | 4.46 bps |
| [Dec 8](https://github.com/jimmy-sim/orderbook-lab/tree/75545fe4655867c54ac6800c4a0c8092bda977e5/examples/demo_results) | 348 | 0.281 | 0.098 | 1.27 bps |
| [Dec 14](https://github.com/jimmy-sim/orderbook-lab/tree/c86db65917534fd4158a43cdfabe7f303b413468/examples/demo_results) | 444 | 0.295 | 0.104 | 1.20 bps |
| [Dec 18](../examples/demo_results) | 548 | 0.299 | 0.107 | 1.14 bps |

These are overlapping samples. I recomputed the time blocks and picked the highest gross return again at each date. The first estimate of 4.46 basis points per trade fell to 1.14 as the sample grew.

I also [scored imbalance directly](../orderbook/fixed_holdout.py) after December 1 at 12:00 UTC, without fitting a model. Its one-second rank IC was positive on [all 18 recorded dates](../examples/demo_results/fixed_holdout_daily.csv) in both markets. Coverage varied and adjacent returns overlap.

[Forecasts by horizon](figures/decay.png) · [Daily scores and coverage](figures/holdout_daily.png)

### What changed when I paid the spread?

I compared [128 settings](../examples/demo_results/cost_trades.csv) across two markets, four models, four horizons and four signal cutoffs. The first test block supplies scores for calibration. Each later block uses only earlier scores to set the cutoff. After entry, I ignored new signals for the forecast horizon.

These two BTC settings ranked first before and after the spread, respectively. Both use the full ridge regression, labeled `ols` in the exports. The cutoff is a percentile of earlier absolute scores. Amounts are mean basis points per simulated trade.

| Horizon | Top fraction | Trades | Gross | Spread paid | After spread | After fees |
|---|---:|---:|---:|---:|---:|---:|
| 5 s | 0.1% | 10,578 | 1.144 | 0.663 | 0.481 | −9.519 |
| 30 s | 10% | 30,605 | 0.741 | 0.066 | 0.675 | −9.325 |

The five-second rule paid about ten times as much spread per trade. I subtracted half the spread at entry and half at exit, then charged 5 basis points per side. Even the best result in hindsight could cover only 0.337 basis points per side. The [fee scenarios](figures/edge_vs_fees.png) are assumptions. The simulations omit latency, market impact and borrowing costs.

## 2. When did imbalance matter most?

I grouped the book by depth (size at the two best prices) and volatility (the standard deviation of 100 ms returns over 30 seconds). I set [boundaries](../examples/demo_results/regime_thresholds.csv) that split each measure into thirds using data before the December 1 cutoff. I then compared deep and thin books on the same later dates.

In the highest volatility band, BTC imbalance ranked one-second returns better in deep books on 18 of 18 dates. The median difference in rank IC was +0.130. For ETH it was −0.020, with deep books ahead on 6 dates. Only two BTC dates had at least an hour in each of the four groups needed to compare that gap between quiet and volatile periods.

[Paired daily results](figures/depth_gap.png) · [Coverage checks](../examples/demo_results/interaction_summary.csv)

## 3. Could I trade just those conditions?

I [simulated a trade](../orderbook/regime_costs.py) at each whole second with a nonzero imbalance, buying when bid size was larger and selling short otherwise. I closed one second later. I also tried requiring at least 95% of the size on one side.

The strongest BTC ranking and the highest return after the spread came from different groups. This chart uses all nonzero signals for the trading comparison.

![BTC forecasts peaked at medium volatility and deep books. Returns after the spread peaked at high volatility and medium depth.](figures/forecast_vs_return.png)

Across both rules, the best BTC group in hindsight had high volatility, deep books and strong imbalance. It retained 0.368 basis points per trade before fees. None of the [80 overlapping comparisons](../examples/demo_results/regime_costs_fees.csv) broke even at any positive fee I tested.

## 4. What if I waited for someone to trade with me?

A resting bid can buy below the midpoint, but it can also fill just before the price falls. I [replayed trades under three queue assumptions](passive.md). All 12 combinations of side, market and queue lost money on average before fees, including the most optimistic queue position.

## 5. Could I avoid the worst fills?

I [tested a filter](avoidance.md) against submitting the same number of quotes at random each day. With the order behind displayed size, ETH beat that benchmark on all 18 dates and still lost money every day. Fewer fills meant lower fees, explaining 73% of the improvement. The BTC filter did worse than random selection overall.

I reused the same dates to explore these rules. I’d want a separate recording period before drawing conclusions about how often the patterns repeat.

[Notebook](../notebooks/project_walkthrough.ipynb) · [Saved results](../examples/demo_results/README.md) · [Running the studies](running.md)
