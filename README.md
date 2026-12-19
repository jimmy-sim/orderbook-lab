# orderbook-lab

**Can the live Coinbase order book predict where Bitcoin's price moves in the next few seconds, and does that prediction survive trading costs?**

This repo is my end-to-end answer. It covers an always-on recorder for Coinbase's live market data, a feature and labeling pipeline that won't let the future leak into the past, time-ordered model evaluation, and a cost model that checks whether any edge survives the spread and exchange fees.

Research only. Nothing here places orders or needs an account. It only listens to Coinbase's free public feed.

*Built by [Jimmy Sim](https://github.com/Jimmy-Sim), UC Berkeley (Applied Math & CS).*

---

## Results through December 18, 2026

**Order book imbalance helped predict one-second price moves, especially for BTC. None of the 128 simulated strategies covered the spread and the lowest positive taker fee tested.**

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

[`regimes.py`](regimes.py) compares the same one-second imbalance rule across three market conditions. The analysis uses the December 1, 2026 12:00 UTC cutoff and studies BTC and ETH separately.

| Dimension | Measurement at prediction time | Groups |
|---|---|---|
| Volatility | Standard deviation of 100 ms mid-price log returns in basis points over the preceding 30 seconds | Quiet, medium, volatile |
| Displayed depth | Sum of sizes at the best bid and ask in BTC or ETH, a proxy for liquidity | Thin, medium, deep |
| Time of day | UTC hour of the snapshot | 00–06, 06–12, 12–18, 18–24 |

For each market, I use observations strictly before the cutoff to estimate the 33⅓ and 66⅔ percentiles of volatility and depth. Values equal to a boundary go into the lower group. The analysis scores later snapshots only. Each observation needs 30 seconds of history and one second of future data on an uninterrupted 100 ms grid. Even one missed tick or a logged resync invalidates a window. This stricter filter can reduce coverage relative to Phase 1.

With local book recordings spanning the cutoff, run the analysis independently of the recorder and model training.

```bash
uv run --frozen python regimes.py
```

The script writes three aggregate tables and a figure under `results/` and packages those four files in `results/regimes.zip`.

- `regime_thresholds.csv` records the calibration sample sizes and boundaries.
- `regime_daily.csv` reports sample counts, rank IC, direction accuracy on nonzero signals and moves, and the share of flat returns. Each snapshot enters one group per dimension.
- `regime_summary.csv` gives each observed UTC date equal weight in the medians. Constant signals or returns leave rank IC undefined. The summary excludes undefined values and reports the number of dates with a valid score.
- `regimes.png` plots the daily rank ICs and their medians. A higher median indicates a stronger typical association between imbalance and the next one-second return.

These comparisons are exploratory. I chose the groups after reviewing Phase 1. The groups can cover different dates, volatility and depth can move together, and nearby returns overlap. The analysis measures association.

### Does the relationship between depth and predictability change with volatility?

[`interaction.py`](interaction.py) groups individual snapshots by both depth and volatility. It uses the same cutoff, thresholds and continuity checks as `regimes.py`. The separate summaries in `regimes.zip` cannot recover which conditions occurred together, so this step reads the local book recordings directly.

```bash
uv run --frozen python interaction.py
```

For each market and UTC date, the analysis measures rank IC within each of nine possible combinations. Two comparisons answer different questions.

1. **Depth gap.** Within one volatility band, subtract the thin-book IC from the deep-book IC. A positive gap means imbalance had a stronger positive relationship with the next one-second return in deep books.
2. **Interaction.** Subtract one band's depth gap from another on the same date. For example, a volatile gap of 0.08 and a quiet gap of 0.13 give a volatile-minus-quiet difference of −0.05. In this example, the depth gap was smaller in volatile conditions.

The summary takes the median of the daily differences. A date contributes only when all required correlations are defined. The `_1h` columns repeat the comparison with at least 36,000 valid snapshots per required group, equivalent to one hour of coverage in total. The observations can overlap and the bands still contain variation in volatility. These comparisons are descriptive.

`results/interaction.zip` contains the daily group scores, paired differences, summary, calibration thresholds and a chart. Raw recordings and per-snapshot predictions stay local.

## Phase 3 — Can trading selectively cover the spread and fees?

[`regime_costs.py`](regime_costs.py) simulates one-second trades using the imbalance rule and the same entry conditions as Phase 2. It reads local book recordings directly and requires no model training.

```bash
uv run --frozen python regime_costs.py
```

At each whole UTC second after the cutoff, positive imbalance triggers a simulated long and negative imbalance triggers a short. Zero signals are skipped. The position closes one second later, before any new entry. The fixed schedule prevents overlap and allows each filter to skip trades without changing the timing of other opportunities. The primary rule uses all nonzero signals. A sensitivity check requires absolute imbalance of at least 0.90, meaning one side holds at least 95% of the size displayed at the best bid and ask combined.

For each completed trade, the simulation takes the signed mid-price log return in basis points, subtracts half the entry spread and half the exit spread, then subtracts the taker fee twice. Flat prices still incur costs. An interruption or invalid exit quote leaves the return unknown. The tables count those signals as missing exits and exclude them from return averages.

`results/regime_costs.zip` contains daily estimates, a summary, all six fee scenarios, the calibration thresholds and a chart. The summary and chart use the lowest positive taker fee tested (5 bps per side). Each rule has its own baseline covering all conditions.

- **Net return** is the mean in bps per completed trade. A positive number indicates a modeled profit. The break-even fee per side is half the mean return after the spread.
- **Relative performance** compares each group with its baseline. The chart colors show the difference in per-trade averages. The summary also reports the median of daily differences on matched UTC dates. A group can outperform the baseline and still lose money.
- **Coverage** includes trade counts and dates traded. Each trade can appear in several summaries, such as its UTC window and its depth–volatility cell. Only disjoint groups can be added together.

This exploratory backtest assumes immediate fills at the best quotes, equal notional and the ability to short. It omits latency, slippage beyond the spread, market impact and borrowing costs. The filters were chosen after studying this sample. A separate recording period is needed to test whether any apparent advantage persists.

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
```

| File | What it does |
|---|---|
| [`recorder.py`](recorder.py) | Keeps a live copy of the BTC and ETH order books. Saves the top 10 price levels every 100 ms and every trade. Reconnects automatically and logs every gap. |
| [`recorder.sh`](recorder.sh) | Start, stop and status commands. `install` registers a macOS login job that restarts after a crash. |
| [`features.py`](features.py) | Turns raw snapshots into predictors (spread, order book imbalance, microprice, trade flow, recent returns, volatility) and into labels (future price moves at 1/5/30/60 s). |
| [`evaluate.py`](evaluate.py) | Trains four models (from a one-feature baseline to gradient-boosted trees) and scores them on future data only. |
| [`costs.py`](costs.py) | Simulates a simple one-position-at-a-time strategy on the predictions and computes profit after spread and fees across six fee tiers. |
| [`regime_costs.py`](regime_costs.py) | Compares one-second imbalance trades across depth, volatility and UTC hours after spread and taker fees. |
| [`run_all.py`](run_all.py) | One command runs the whole pipeline, from raw data to results; runtime grows with the recording. |
| [`plots.py`](plots.py) | Redraws the figures in this README from the latest results as clean SVGs. |
| [`stability.py`](stability.py) | Summarizes out-of-sample correlation and direction accuracy by UTC day in `results/daily_stability.csv`. |
| [`fixed_holdout.py`](fixed_holdout.py) | Tracks a predeclared one-second order-book imbalance rule on data recorded after Dec 1, 2026 at 12:00 UTC. |
| [`automation.sh`](automation.sh) | On macOS, installs a daily launchd job that runs the evaluation and redraws the figures. |
| [`notebooks/project_walkthrough.ipynb`](notebooks/project_walkthrough.ipynb) | Research notebook documenting the order book, leakage controls, model results, and trading costs. |
| [`tests/`](tests) | Checks the subtle parts on hand-built data (see below). |

GitHub Actions runs the tests and executes the notebook with its bundled results on each push to `main` and on pull requests. This checks that the public demonstration works without local raw data.

---

## Validation safeguards

Several failure modes can inflate apparent predictive performance. The project addresses each with a targeted test:

1. **No looking into the future.** Every feature uses only data available at that moment. *(`test_forward_return_and_no_lookahead_in_features`)*
2. **No reaching across outages.** If the connection drops for 20 minutes, a "60-second return" spanning the outage is meaningless. The data is split into segments at every gap or resync, and no window or label crosses a segment edge. *(`test_labels_and_windows_do_not_cross_gaps`, `test_resync_breaks_segment_even_without_time_gap`)*
3. **Test on the future, never on shuffled data.** Models train on earlier data and are tested on later data, with a 120-second embargo so labels that look ahead into the test period can't leak into training. *(`test_walk_forward_is_time_ordered_with_embargo`)*
4. **Count who actually traded.** Coinbase reports the *maker's* side of each trade. The recorder flips it to the *taker's* side, the one who crossed the spread, which is what trade-flow signals need. *(`test_trade_binning_and_flow_sign`)*
5. **No peeking when choosing which signals to trade.** The confidence cut-off is set from earlier test periods only, and the first period is never traded. *(`test_threshold_uses_only_earlier_folds`)*

---

## Reproduce the analysis

Requires macOS or Linux, Python 3.12+ and [uv](https://docs.astral.sh/uv/).

To view the research notebook, run `uv run --with jupyterlab --frozen jupyter lab` from this directory and open `notebooks/project_walkthrough.ipynb`. It uses current `results/` tables when available and otherwise uses the dated snapshot in `examples/demo_results/`; it never starts the recorder or places trades.

```bash
git clone https://github.com/jimmy-sim/orderbook-lab && cd orderbook-lab
uv sync

uv run python recorder.py --products BTC-USD --minutes 2 --flush 30   # 2-minute test recording
uv run pytest -q

./recorder.sh start      # record in the background
./recorder.sh status     # show recorder state, disk use, and gap count
uv run python run_all.py # rebuild every result into results/
uv run python plots.py   # redraw the charts in docs/
```

For unattended recording on an always-on machine such as a Mac Mini, run `./recorder.sh install`. It starts at login and restarts after a crash while that user session is active. Locking the screen is fine; sleep, shutdown, and logout stop collection, and a reboot requires a new login. Keep the repo outside Desktop and Documents, because macOS blocks background access there. In System Settings, turn on *Prevent automatic sleeping when the display is off* and *Start up automatically after a power failure*; the latter powers on the Mac but does not log in to start the job.

To refresh results and charts automatically on that Mac, run `./automation.sh install` once. It starts an evaluation immediately and then runs daily at 4:00 AM local time while the Mac is on and the user is logged in. A new login also starts a run; days missed while the Mac was off are not replayed. Each run also writes a descriptive day-by-day signal report to `results/daily_stability.csv`. A separate fixed-rule report in `results/fixed_holdout_daily.csv` measures top-of-book imbalance against one-second future returns only after Dec 1, 2026 at 12:00 UTC; its rule and cutoff should stay unchanged during the holdout period. The recorder keeps running during evaluation; it writes complete Parquet files atomically. Check `./automation.sh status` for the last run and `logs/automation.log` for details. Run `./automation.sh uninstall` to remove only the daily job. Charts in `docs/` change after each run; review them before committing. The written interpretation in this README still needs human review when the findings change.

Data goes to `data/` and results to `results/`. Neither is committed. The recorder adds about 200 MB a day for two products.

---

## Limitations and what's next

- **More market regimes.** The sample spans 25 calendar dates. An independent recording period would help check whether differences between regimes persist.
- **A realistic maker simulation.** The cost model's maker case assumes passive orders always fill. The real question for a market maker is where an order sits in the queue and whether it fills just before the price moves against it. Modeling that is the natural next step.
- **One exchange, two products.** Other venues and less liquid coins may behave differently.

---

<details>
<summary>Notes on the Coinbase feed</summary>

- `level2_batch` is the unauthenticated order book channel: the same updates as `level2`, sent in 50 ms batches.
- In Coinbase `match` messages, `side` is the **maker's** side. The recorder converts it to `taker_side`.
- Missed trades are detected from gaps in Coinbase's consecutive trade IDs. Book resyncs, reconnects and missed trades are all appended to `data/gaps.jsonl`.
- Fees: Coinbase doesn't publish a single public fee table, so `costs.py` uses a grid of scenarios. `REFERENCE` selects the default tier for summary output; the appropriate tier depends on the account.

</details>
