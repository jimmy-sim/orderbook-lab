# orderbook-lab

**Can the live Coinbase order book predict where Bitcoin's price moves in the next few seconds, and does that prediction survive trading costs?**

This repo is my end-to-end answer. It covers an always-on recorder for Coinbase's live market data, a feature and labeling pipeline that won't let the future leak into the past, time-ordered model evaluation, and a cost model that checks whether any edge survives the spread and exchange fees.

Research only. Nothing here places orders or needs an account. It only listens to Coinbase's free public feed.

*Built by [Jimmy Sim](https://github.com/Jimmy-Sim), UC Berkeley (Applied Math & CS).*

---

## The short answer (so far)

**In the evaluated sample, order-book features predict short-horizon mid-price moves, but the modeled edge does not cover taker trading costs.**

> Preliminary: these committed figures summarize about 348 recorded hours per product (BTC-USD and ETH-USD, Nov 24–Dec 8, 2026 UTC). They are a dated snapshot, not a live dashboard.

How well the models predict, measured only on data they never trained on:

| | 1 s ahead | 5 s ahead | 30 s ahead | 60 s ahead |
|---|---|---|---|---|
| **BTC-USD** rank correlation | **0.28** | 0.18 | 0.08 | 0.06 |
| BTC-USD right direction* | 67% | 60% | 54% | 53% |
| **ETH-USD** rank correlation | 0.10 | 0.07 | 0.04 | 0.03 |

\*Counting only the times the price actually moved. 50% is a coin flip.

![Average price move one second later, by order book imbalance for BTC-USD and ETH-USD](docs/signal.svg)

![Out-of-sample rank correlation by horizon: BTC falls from 0.28 at 1 second to 0.06 at 60 seconds; ETH from 0.10 to 0.03](docs/decay.svg)

- **Fast decay:** BTC rank correlation falls from 0.28 at one second to 0.06 at 60 seconds.
- **A simple baseline remains strong:** top-of-book imbalance alone reaches 0.26 rank correlation at one second, versus 0.28 for the all-feature logistic model. Gradient-boosted trees do not improve on it at this horizon.
- **The longer sample weakens the headline result:** the earlier 98-hour snapshot showed 0.35 one-second BTC rank correlation and a selected gross edge of 4.46 basis points; the 348-hour snapshot shows 0.28 and 1.27 basis points, respectively. The change highlights variation across market periods.
- **Trading costs still dominate:** among settings with at least 30 simulated trades, the highest BTC gross result is 1.27 basis points per trade at five seconds. After the modeled spread and even the high-volume taker fee, it is −9.66 basis points; the typical retail scenario is −119.66 basis points. Selecting the highest gross setting after seeing the grid is optimistic. Passive-order estimates also assume fills that are not guaranteed.

![Best BTC gross edge per trade with at least 30 trades, 1.27 bps, next to round-trip taker fees from 10 bps (high-volume tier) to 240 bps (highest retail tier)](docs/edge_vs_fees.svg)

The takeaway: the predictive relationship persists in the longer sample, but it is weaker and does not cover the modeled taker costs. This is a research result, not a live trading strategy.

### Predeclared future-data check

A separate rule fixed before the December 1 cutoff uses only top-of-book imbalance to predict the one-second move. Its daily rank correlation stayed positive in both products over the eight UTC days through December 8, but varied substantially: **0.17–0.38 for BTC** and **0.08–0.11 for ETH**. December 1 starts at the cutoff, and December 4 has fewer observations because of recording gaps. Nearby 100 ms observations are correlated, so their counts are not independent trials. The daily measurements are included in [`fixed_holdout_daily.csv`](examples/demo_results/fixed_holdout_daily.csv).

![Daily rank correlation for the predeclared imbalance rule: positive but variable for BTC-USD and ETH-USD from December 1 through December 8](docs/holdout_daily.svg)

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
uv run pytest -q                                                      # 12 tests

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

- **More market regimes.** Roughly two weeks of data cover weekdays and weekends but still only a limited set of volatility and liquidity conditions.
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
