# orderbook-lab

**Can Coinbase order book imbalance predict the next price move, and can a trader earn enough to cover execution costs?**

I recorded BTC-USD and ETH-USD every 100 ms for about **548 hours per market**. Order book imbalance predicted one-second price moves, especially for BTC. Trading on that signal lost money after costs. Even with zero fees, all 12 passive entry simulations lost money on average.

A risk filter reduced ETH losses compared with random selection on **all 18 evaluation dates**. Lower fees from fewer fills accounted for **73% of that improvement** under the main queue assumption. The filter still lost money every day.

[Research notebook](notebooks/project_walkthrough.ipynb) · [Aggregate results](examples/demo_results) · [Reproduction instructions](#reproduce-the-analysis)

Research only. The recorder uses Coinbase's public feed. No account is required and the code never places orders.

*Built by [Jimmy Sim](https://github.com/Jimmy-Sim), UC Berkeley (Applied Math & CS).*

---

## Phase 1 — Forecasts through December 18, 2026

I compared four models at four horizons and tested 128 combinations of market, model, horizon and trading threshold. None covered the spread and the lowest positive taker fee tested. One basis point (bp) is 0.01%.

The [recording summary](examples/demo_results/data_summary.csv) covers November 24 through December 18 at 23:00 UTC. Each market has about **548 recorded hours** out of 598 elapsed hours (91.7% coverage). The two books contributed 39.5 million snapshots and 48.8 million trades. Recording gaps break the time series, and the analysis excludes returns that cross them.

### How far ahead does the signal reach?

The logistic model trained on earlier time blocks and predicted later ones. Rank IC measures whether higher prediction scores correspond to higher future mid-price returns. The hit rate counts correct directions when both the prediction and price change were nonzero. At one second, 37.1% of BTC observations had no move.

| Out-of-sample metric | 1 s | 5 s | 30 s | 60 s |
|---|---:|---:|---:|---:|
| BTC-USD rank IC | **0.299** | 0.186 | 0.083 | 0.060 |
| BTC-USD hit rate | 67.5% | 59.9% | 53.8% | 52.7% |
| ETH-USD rank IC | **0.107** | 0.069 | 0.035 | 0.027 |
| ETH-USD hit rate | 54.1% | 52.6% | 51.4% | 51.1% |

![Mean one-second return rises with displayed bid size relative to ask size for both markets](docs/signal.svg)

A linear model using only imbalance at the best bid and ask reached **0.288** one-second BTC rank IC. The full logistic model reached **0.299** and gradient-boosted trees reached **0.301**. All use the same test observations at that horizon.

![BTC rank IC falls from 0.299 at one second to 0.060 at one minute. ETH falls from 0.107 to 0.027.](docs/decay.svg)

### How the estimates changed

| Snapshot | Hours per market | BTC 1 s IC | ETH 1 s IC | Highest BTC gross return per trade |
|---|---:|---:|---:|---:|
| [Nov 28](https://github.com/jimmy-sim/orderbook-lab/tree/06e3df04aa8975605c82d07070f9beef67691f1e/examples/demo_results) | 98 | 0.349 | 0.117 | 4.46 bps |
| [Dec 8](https://github.com/jimmy-sim/orderbook-lab/tree/75545fe4655867c54ac6800c4a0c8092bda977e5/examples/demo_results) | 348 | 0.281 | 0.098 | 1.27 bps |
| [Dec 14](https://github.com/jimmy-sim/orderbook-lab/tree/c86db65917534fd4158a43cdfabe7f303b413468/examples/demo_results) | 444 | 0.295 | 0.104 | 1.20 bps |
| [Dec 18](examples/demo_results) | 548 | 0.299 | 0.107 | 1.14 bps |

The snapshots overlap. Each evaluation recomputes its training and test blocks and selects the highest gross return among settings with at least 30 trades. The November snapshot selected a 60-second tree model. All three December snapshots selected a five-second linear model. The extra 104 hours since December 14 changed one-second rank IC by less than 0.005 for each market.

### Did a fixed rule hold up on later data?

The [predeclared rule](fixed_holdout.py) uses only imbalance at the best bid and ask. It requires no fitting and was fixed before December 1 at 12:00 UTC. Its one-second rank IC was positive on **all 18 observed UTC dates** for both BTC (0.166–0.387) and ETH (0.078–0.138). On the [four newest dates](examples/demo_results/fixed_holdout_daily.csv), December 15–18, BTC scores ranged from 0.317 to 0.341 and ETH scores from 0.105 to 0.122.

![Daily rank IC and valid hours for BTC and ETH from December 1 to 18. December 9 and 11 each have less than nine hours of observations.](docs/holdout_daily.svg)

The lower panel counts valid 100 ms observations in hours. The first and last dates are partial, and December 9 and 11 each have fewer than nine hours. Nearby returns overlap, so the sample counts overstate the number of independent observations.

### Could a trade cover costs?

The highest gross BTC return came from 10,578 simulated five-second trades using the top 0.1% signal threshold. The average **1.14 basis points** of gross return fell to **0.48** after the spread. Paying 5 basis points per side brought the result to **−9.52 bps** per trade. The typical retail scenario returned **−119.52 bps**.

![Highest BTC gross return of 1.14 basis points alongside round-trip taker fees ranging from 10 to 240 basis points](docs/edge_vs_fees.svg)

The spread changed which strategy ranked first. Across [all 128 settings](examples/demo_results/cost_trades.csv), a 30-second BTC linear model retained the most **after the spread**, about 0.675 bps per trade. That leaves room for a fee of only 0.337 bps per side. Even with hindsight, the best setting lost **9.33 bps** per trade at the lowest positive fee. The zero-fee scenario is a benchmark. Passive-order estimates assume every order fills.

---

## Phase 2 — When is the imbalance signal strongest?

I kept the [fixed one-second rule](fixed_holdout.py) and compared it across market conditions from December 1 at 12:00 UTC through December 18. I measured depth as the combined size at the best bid and ask, and volatility as the standard deviation of 100 ms mid-price log returns over the previous 30 seconds.

For each market, I set the [group boundaries](examples/demo_results/regime_thresholds.csv) at the ⅓ and ⅔ quantiles of observations before the cutoff. Every scored observation requires 30 seconds of history and one second of future prices without a missed tick or book resync. That left **12,221,773 BTC** and **12,825,054 ETH** observations.

### Depth, volatility and time of day

Each number below is a [median daily rank IC](examples/demo_results/regime_summary.csv). Higher values mean that larger imbalance scores corresponded more closely to larger future returns. Each available UTC date has equal weight.

| Market | Thin | Medium depth | Deep | Quiet | Medium volatility | High volatility |
|---|---:|---:|---:|---:|---:|---:|
| BTC-USD | 0.264 | 0.334 | **0.412** | 0.376 | **0.385** | 0.314 |
| ETH-USD | 0.096 | **0.107** | 0.084 | **0.123** | 0.116 | 0.093 |

BTC's signal strengthened with displayed depth. ETH's peaked at medium depth. Both markets had their lowest median IC during **12:00–18:00 UTC** among the four six-hour windows (BTC 0.290, ETH 0.092). These comparisons group one condition at a time, so differences in volatility could help explain the depth pattern.

### Does depth still matter within each volatility band?

I split each date into [nine depth and volatility combinations](examples/demo_results/interaction_cells.csv). Within a band, I subtracted the thin-book IC from the deep-book IC **on the same date**, then took the median of those differences. The counts show how often the gap was positive among dates with both scores.

| Volatility | BTC median gap | BTC deep higher | ETH median gap | ETH deep higher |
|---|---:|---:|---:|---:|
| Quiet | +0.066 | 12/17 | −0.016 | 6/18 |
| Medium | +0.107 | 17/18 | −0.027 | 6/18 |
| High | **+0.130** | **18/18** | **−0.020** | **6/18** |

![Daily deep minus thin rank IC during high volatility. All 18 BTC differences were positive. Six ETH differences were positive.](docs/depth_gap.png)

**The BTC depth advantage held up within high volatility.** Requiring at least one hour of observations in each depth group left 16 dates, all positive. The evidence that volatility itself widens the gap is weaker. The high-volatility gap exceeded the quiet gap on 14 of 17 comparable dates, but only **two dates** had an hour of coverage in all four groups. [Paired comparisons and coverage](examples/demo_results/interaction_summary.csv)

---

## Phase 3 — Can trading selectively cover the spread and fees?

I tested the same imbalance signal at each whole UTC second. A positive signal opened a simulated long and a negative signal opened a short. Each position closed one second later, before the next entry. The primary rule took all nonzero signals. The strong-signal rule required absolute imbalance of at least 0.90, equivalent to at least 95% of displayed top-of-book size on one side.

Across all conditions, the primary rule completed **1,215,005 BTC** and **1,262,265 ETH** simulated trades. The simulation excluded 3,394 BTC and 1,458 ETH signals with unavailable exits. Flat price moves still incurred trading costs.

### Forecast strength and trade value

Among the nine combinations, the strongest BTC forecast came from deep books at medium volatility. The largest average after-spread return for **all nonzero signals** came from medium depth at high volatility, narrowly ahead of deep books in that band. Rank IC measures how well a signal orders returns. Trade value also depends on the size of each move and the spread paid to capture it.

![BTC median daily rank IC peaks at 0.428 in deep books at medium volatility. Mean return after the spread peaks at 0.249 bps at medium depth in high volatility.](docs/forecast_vs_return.png)

### What did the best filters earn?

**None of 80 overlapping comparisons broke even at any positive fee tested.** Each market and signal rule has 20 rows covering a baseline, three volatility bands, three depth groups, nine combinations and four UTC windows. These rows reuse trades. The [fee grid](examples/demo_results/regime_costs_fees.csv) includes five positive fee scenarios and a zero-fee benchmark.

The table shows the [best observed group](examples/demo_results/regime_costs_summary.csv) per market, selected in hindsight. Both used strong signals. All amounts are mean basis points per completed trade. The lowest positive fee was 5 bps per side.

| Market | Volatility / depth | Trades | Gross | Spread cost | After spread | After both fees |
|---|---|---:|---:|---:|---:|---:|
| BTC-USD | High / deep | 133,033 | +0.401 | 0.033 | +0.368 | **−9.632** |
| ETH-USD | High / medium | 62,985 | +0.278 | 0.660 | −0.382 | **−10.382** |

The BTC filter covered just 3.7% of the 10 bp round-trip fee. It beat the unfiltered strong-signal baseline on **17 of 18 dates** and lost money on average on every date after fees. Its break-even fee was **0.184 bps per side**. For ETH, even a zero-fee taker lost money on average in every group because the spread exceeded the gross return.

These results are exploratory. I chose the filters after studying the same sample. The simulation assumes immediate fills at the best quotes, equal notional and the ability to short. It omits latency, additional slippage, market impact and borrowing costs. A separate recording period would be needed to test whether the apparent advantages persist.

---

## Phase 4 — Can a passive order capture the spread?

In Phase 1, the optimistic maker scenario assumed every passive order filled. I [replayed the recorded trades](passive.py) to test when a resting order might actually execute. A resting bid can earn half the spread on entry, but it may fill just as the price starts falling.

Every two seconds after the December 1 cutoff, the replay compares two separate hypothetical orders. The **aligned** policy posts a bid when bid size exceeds ask size and an ask when ask size is larger. The **opposite** policy quotes the other side. Both keep their original price for up to one second.

The recordings show executed trades and aggregate size at each price. Individual queue positions are unknown, so I compare three assumptions for a very small order.

| Queue model | What counts as a fill |
|---|---|
| Front | The first opposing trade at the quote or through it |
| Displayed | Opposing volume at the quote exceeds the initial visible size ahead, or a trade goes through the quote |
| Through | An opposing trade prints strictly beyond the limit, below a bid or above an ask |

### What happened after a fill?

The main simulation uses aligned orders behind the displayed size. The **one-second markout** measures how far the midpoint moved in the position’s favor over the second following the first book sample at or after the fill. A negative markout counts as an adverse move. I then simulated closing the position across the spread, with a 0 bp maker fee on entry and a 5 bp taker fee on exit.

| Market | Quotes | Fills | Fill rate | Adverse moves | Mean markout | Before fees | After fees |
|---|---:|---:|---:|---:|---:|---:|---:|
| BTC-USD | 656,953 | 176,146 | 26.8% | 59.1% | −0.478 | −0.825 | **−5.825** |
| ETH-USD | 652,422 | 122,758 | 18.8% | 54.1% | −0.289 | −1.204 | **−6.204** |

The last three columns are basis points per fill. On BTC, posting a bid or ask earned an average 0.025 bps relative to the initial midpoint. The midpoint moved 0.345 bps against the order between submission and the fill reference, then another 0.478 bps over the next second. Crossing the spread to exit cost 0.027 bps.

![Aligned BTC and ETH orders filled more often at the front of the queue. Mean returns were negative before fees under all three queue assumptions.](docs/passive_queue.png)

**All 12 combinations** of market, side policy and queue assumption [lost money on average before fees](examples/demo_results/passive_summary.csv). Even the best case, aligned BTC orders at the front of the queue, lost 0.172 bps per fill. The simulation cannot observe cancellations ahead of an order or recover its true queue position.

[Replay protocol](docs/passive.md) · [Daily outcomes](examples/demo_results/passive_daily.csv) · [Fee scenarios](examples/demo_results/passive_fees.csv)

---

## Phase 5 — Can a filter reduce adverse selection?

I trained a logistic regression for each market to estimate the risk of an adverse move **if an aligned quote filled**. The predictors describe the book at submission and the preceding second. I used simulated fills before December 1 at 12:00 UTC for training and skipped later quotes whose scores exceeded the 75th percentile of all earlier quote scores.

### Did the filter beat skipping quotes at random?

The benchmark selects the same number of quotes as the filter on each date, uniformly at random. I calculated its expected return exactly. The table uses the displayed queue and the same 5 bp total fee per fill as Phase 4. Returns are **basis points per original opportunity**. Skips and unfilled quotes earn zero.

| Market | Quotes kept | Quote all | Random selection | Risk filter | Filter − random | Dates ahead of random |
|---|---:|---:|---:|---:|---:|---:|
| BTC-USD | 78.0% | −1.562 | −1.220 | −1.241 | **−0.021** | 4/18 |
| ETH-USD | 66.5% | −1.167 | −0.728 | −0.640 | **+0.088** | 18/18 |

![Daily net return of filtered quotes minus expected random selection. ETH exceeded the benchmark on all 18 dates and BTC on four.](docs/avoidance_daily.png)

**ETH filled less often.** Of 433,581 retained quotes, 68,860 filled. A random selection of the same daily size would have filled about 77,194 times. The resulting fee savings contributed 0.064 of the 0.088 bp improvement per opportunity, or **73%**. ETH beat the benchmark on all 18 dates under each queue assumption. With the displayed queue, the filtered strategy still lost money on every date for both markets.

**BTC filled more often.** About 3,386 additional fills relative to random selection cost 0.026 bps per opportunity in extra fees, erasing a 0.005 bp advantage before fees.

Among filled orders, the share followed by an adverse move fell from 59.14% to 58.61% for BTC and from 54.08% to 53.82% for ETH. The [test AUC](examples/demo_results/avoidance_models.csv) was **0.519 for BTC** and **0.503 for ETH** among displayed-queue fills. An AUC of 0.500 represents chance ranking. The ETH model barely distinguished adverse fills from other fills. These results are exploratory because Phase 4 had already examined the same dates.

[Filter design](docs/avoidance.md) · [Daily comparisons](examples/demo_results/avoidance_daily.csv) · [All queue assumptions](examples/demo_results/avoidance_summary.csv)

---

## How it works

```mermaid
flowchart LR
    A[Coinbase public<br/>WebSocket feed] --> B[recorder.py<br/>while Mac is on and logged in]
    B --> C[(Parquet files<br/>hourly folders)]
    B --> G[(gaps.jsonl<br/>every outage logged)]
    C --> D[features.py<br/>features + labels]
    G --> D
    D --> E[evaluate.py<br/>walk-forward models]
    E --> F[costs.py<br/>does it survive fees?]
    F --> R[results/*.csv]
    C --> H[regimes.py<br/>entry conditions]
    G --> H
    H --> I[interaction.py<br/>paired depth gaps]
    H --> J[regime_costs.py<br/>one-second returns]
    C --> K[passive.py<br/>queue and execution replay]
    G --> K
    K --> R
    K --> L[avoidance.py<br/>pre-quote risk filter]
    L --> R
    H --> R
    I --> R
    J --> R
```

| File | What it does |
|---|---|
| [`recorder.py`](recorder.py) | Keeps a live copy of the BTC and ETH order books. Saves the top 10 price levels every 100 ms and every trade. Reconnects automatically and logs every gap. |
| [`recorder.sh`](recorder.sh) | Start, stop and status commands. `install` registers a macOS login job that restarts after a crash. |
| [`features.py`](features.py) | Turns raw snapshots into predictors (spread, order book imbalance, microprice, trade flow, recent returns, volatility) and into labels (future price moves at 1/5/30/60 s). |
| [`evaluate.py`](evaluate.py) | Trains four models (from a one-feature baseline to gradient-boosted trees) and scores them on future data only. |
| [`costs.py`](costs.py) | Simulates a simple one-position-at-a-time strategy on the predictions and computes profit after spread and fees across six fee tiers. |
| [`regimes.py`](regimes.py) | Scores imbalance by volatility, displayed depth and UTC window. |
| [`interaction.py`](interaction.py) | Compares deep and thin books within the same date and volatility band. |
| [`regime_costs.py`](regime_costs.py) | Compares one-second imbalance trades across depth, volatility and UTC hours after spread and taker fees. |
| [`passive.py`](passive.py) | Replays passive entries against actual trade prints, measures adverse selection and simulates taker exits. |
| [`avoidance.py`](avoidance.py) | Tests a fixed adverse selection filter against all aligned quotes and random selection at the same daily quote count. |
| [`run_all.py`](run_all.py) | Runs the Phase 1 evaluation from raw data. Runtime grows with the recording. |
| [`plots.py`](plots.py) | Redraws the Phase 1 figures from the latest local evaluation. |
| [`stability.py`](stability.py) | Summarizes out-of-sample correlation and direction accuracy by UTC day in `results/daily_stability.csv`. |
| [`fixed_holdout.py`](fixed_holdout.py) | Tracks a predeclared one-second order-book imbalance rule on data recorded after Dec 1, 2026 at 12:00 UTC. |
| [`automation.sh`](automation.sh) | On macOS, installs a daily launchd job that runs the evaluation and redraws the figures. |
| [`notebooks/project_walkthrough.ipynb`](notebooks/project_walkthrough.ipynb) | Reproduces comparisons across all five phases from aggregate tables and illustrates leakage controls on a constructed book. |
| [`tests/`](tests) | Checks the subtle parts on hand-built data (see below). |

GitHub Actions runs the tests and executes the notebook with its bundled results on each push to `main` and on pull requests. This checks that the public demonstration works without local raw data.

---

## Validation safeguards

Several failure modes can inflate apparent predictive performance. The tests cover five common sources of bias.

1. **No looking into the future.** Every feature uses only data available at that moment. *(`test_forward_return_and_no_lookahead_in_features`)*
2. **No reaching across outages.** If the connection drops for 20 minutes, a "60-second return" spanning the outage is meaningless. The data is split into segments at every gap or resync, and no window or label crosses a segment edge. *(`test_labels_and_windows_do_not_cross_gaps`, `test_resync_breaks_segment_even_without_time_gap`)*
3. **Test on the future, never on shuffled data.** Models train on earlier data and are tested on later data, with a 120-second embargo so labels that look ahead into the test period can't leak into training. *(`test_walk_forward_is_time_ordered_with_embargo`)*
4. **Count who actually traded.** Coinbase reports the *maker's* side of each trade. The recorder flips it to the *taker's* side, the one who crossed the spread, which is what trade-flow signals need. *(`test_trade_binning_and_flow_sign`)*
5. **Phase 1 trading thresholds.** The confidence cut-off is set from earlier test periods only, and the first period is never traded. *(`test_threshold_uses_only_earlier_folds`)*

---

## Reproduce the analysis

Requires macOS or Linux, Python 3.12+ and [uv](https://docs.astral.sh/uv/).

### Run the notebook without raw data

The [executed notebook](notebooks/project_walkthrough.ipynb) includes its figures and tables. A fresh clone reads the [December 18 snapshot](examples/demo_results/README.md) and rebuilds the comparisons from aggregate data. The notebook identifies its data sources and never starts the recorder.

```bash
git clone https://github.com/jimmy-sim/orderbook-lab && cd orderbook-lab
uv sync --frozen
uv run --frozen pytest -q
uv run --with jupyterlab --frozen jupyter lab notebooks/project_walkthrough.ipynb
```

### Rebuild from local recordings

A two-minute feed check is available with `uv run --frozen python recorder.py --products BTC-USD --minutes 2 --flush 30`. The full study requires BTC and ETH recordings. Phases 2 and 3 require data on both sides of the December 1, 2026 12:00 UTC cutoff. A new recording alone cannot reproduce the historical sample.

```bash
uv run --frozen python run_all.py
uv run --frozen python stability.py
uv run --frozen python plots.py
uv run --frozen python regimes.py
uv run --frozen python interaction.py
uv run --frozen python regime_costs.py
```

The last three commands each read the recorded books directly. They write aggregate CSVs and a chart under `results/` and package them in `regimes.zip`, `interaction.zip` and `regime_costs.zip`, respectively. The notebook generates the figures for Phases 2–5 from the aggregate tables.

Phase 4 uses both the recorded books and the trade files after December 1, 2026 at 12:00 UTC. It runs independently of the earlier commands.

```bash
uv run --frozen python passive.py
```

The replay processes one market and UTC date at a time. `results/passive.zip` contains four aggregate CSVs and a figure. Raw observations stay local.

Phase 5 reads the same raw files on **both sides** of the December 1 cutoff. The [risk filter](docs/avoidance.md) runs the passive simulation internally. It leaves Phase 4 outputs unchanged.

```bash
uv run --frozen python avoidance.py
```

`results/avoidance.zip` contains daily and pooled comparisons, model diagnostics and a chart.

### Recorder and Phase 1 automation

On macOS, `./recorder.sh install` starts recording at login and restarts the recorder after a crash. Locking the screen allows collection to continue. Sleep, shutdown and logout interrupt it. Even with automatic restart after a power failure, recording requires a new login. Keep the repository outside Desktop and Documents to avoid macOS background access restrictions. For continuous collection, enable *Prevent automatic sleeping when the display is off* in System Settings.

`./automation.sh install` runs Phase 1 immediately, at login and daily at 4:00 AM local time while the Mac is on and the user is logged in. It skips missed days. The job updates the model results, daily stability and fixed-rule reports, and Phase 1 figures in `docs/`. The recorder can keep running because it publishes completed Parquet files atomically. Phases 2–5 run separately.

`./automation.sh status` reports the latest run. Detailed logs are in `logs/automation.log`. Running `./automation.sh uninstall` removes the scheduled analysis and leaves the recorder unchanged.

Data goes to `data/` and results to `results/`. Neither is committed. The recorder adds about 200 MB a day for two products.

---

## Limitations and what's next

- **More market regimes.** The sample spans 25 calendar dates. An independent recording period would help check whether differences between regimes persist.
- **Queue uncertainty.** Phase 4 estimates fills from prints. Order-level data would help distinguish cancellations ahead of an order from those behind it and test the queue assumptions.
- **One exchange, two products.** Other venues and less liquid coins may behave differently.

---

<details>
<summary>Notes on the Coinbase feed</summary>

- `level2_batch` is the unauthenticated order book channel: the same updates as `level2`, sent in 50 ms batches.
- In Coinbase `match` messages, `side` is the **maker's** side. The recorder converts it to `taker_side`.
- Missed trades are detected from gaps in Coinbase's consecutive trade IDs. Book resyncs, reconnects and missed trades are all appended to `data/gaps.jsonl`.
- Fees: Coinbase doesn't publish a single public fee table, so `costs.py` uses a grid of scenarios. `REFERENCE` selects the default tier for summary output; the appropriate tier depends on the account.

</details>
