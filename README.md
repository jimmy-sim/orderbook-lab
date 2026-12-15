# orderbook-lab

**Can the live Coinbase order book predict where Bitcoin's price moves in the next few seconds, and does that prediction survive trading costs?**

This repo is my end-to-end answer. It covers an always-on recorder for Coinbase's live market data, a feature and labeling pipeline that won't let the future leak into the past, time-ordered model evaluation, and a cost model that checks whether any edge survives the spread and exchange fees.

Research only. Nothing here places orders or needs an account. It only listens to Coinbase's free public feed.

*Built by [Jimmy Sim](https://github.com/Jimmy-Sim), UC Berkeley (Applied Math & CS).*

---

## Results through December 14, 2026

**The order book helped predict the next one-second price move, especially for BTC. None of the 126 tested settings covered the spread and the lowest positive taker fee tested.**

The [recording summary](examples/demo_results/data_summary.csv) covers November 24 to about noon UTC on December 14. Each market has about **444 recorded hours** out of 491 elapsed hours. The two books contributed 32.0 million snapshots in total. Recording gaps break the time series, and the analysis excludes returns that cross them.

### How far ahead does the signal reach?

The logistic model trained on earlier time blocks and predicted later ones. Rank IC measures whether higher prediction scores correspond to higher future mid-price returns. The hit rate counts correct directions when both the prediction and price change were nonzero. At one second, 40.3% of BTC observations had no move.

| Out-of-sample metric | 1 s | 5 s | 30 s | 60 s |
|---|---:|---:|---:|---:|
| BTC-USD rank IC | **0.295** | 0.194 | 0.086 | 0.062 |
| BTC-USD hit rate | 67.6% | 60.7% | 54.0% | 52.8% |
| ETH-USD rank IC | **0.104** | 0.068 | 0.039 | 0.031 |
| ETH-USD hit rate | 54.0% | 52.6% | 51.6% | 51.2% |

![Mean one-second return rises with displayed bid size relative to ask size for both markets](docs/signal.svg)

A linear model using only imbalance at the best bid and ask reached **0.281** one-second BTC rank IC. The full logistic model reached **0.295** and gradient-boosted trees reached **0.294**. All use the same test observations at that horizon.

![BTC rank IC falls from 0.295 at one second to 0.062 at one minute. ETH falls from 0.104 to 0.031.](docs/decay.svg)

### How the estimates changed

| Snapshot | Hours per market | BTC 1 s IC | ETH 1 s IC | Highest BTC gross return per trade |
|---|---:|---:|---:|---:|
| [Nov 28](https://github.com/jimmy-sim/orderbook-lab/tree/06e3df04aa8975605c82d07070f9beef67691f1e/examples/demo_results) | 98 | 0.349 | 0.117 | 4.46 bps |
| [Dec 8](https://github.com/jimmy-sim/orderbook-lab/tree/75545fe4655867c54ac6800c4a0c8092bda977e5/examples/demo_results) | 348 | 0.281 | 0.098 | 1.27 bps |
| [Dec 14](examples/demo_results) | 444 | 0.295 | 0.104 | 1.20 bps |

The snapshots overlap. Each evaluation recomputes its training and test blocks and selects its highest gross return from the settings with at least 30 trades. The first snapshot selected a 60-second tree model. Both December snapshots selected a five-second linear model. These comparisons describe sensitivity to the sample and model selection.

### Did a fixed rule hold up on later data?

The [predeclared rule](fixed_holdout.py) uses top-of-book imbalance alone. It requires no fitting and was fixed before December 1 at 12:00 UTC. Its one-second rank IC was positive on **all 14 observed UTC dates** for both BTC (0.166–0.387) and ETH (0.078–0.138). The [daily scores](examples/demo_results/fixed_holdout_daily.csv) show substantial variation, especially for BTC.

![Daily rank IC and valid hours for BTC and ETH from December 1 to 14. December 9 and 11 each have less than nine hours of observations.](docs/holdout_daily.svg)

The lower panel counts valid 100 ms observations in hours. The first and last dates are partial, and December 9 and 11 each have fewer than nine hours. Nearby returns overlap, so the sample counts overstate the number of independent observations.

### Could a trade cover costs?

The highest gross BTC return came from 7,787 simulated five-second trades using the top 0.1% signal threshold. The average **1.20 basis points** of gross return fell to **0.36** after the spread. Paying 5 basis points per side brought the result to **−9.64 bps** per trade. The typical retail scenario returned **−119.64 bps**.

![Highest BTC gross return of 1.2 basis points alongside round-trip taker fees ranging from 10 to 240 basis points](docs/edge_vs_fees.svg)

Selecting by gross return can favor expensive trades. Across [all 126 eligible settings](examples/demo_results/cost_trades.csv), the best result **after the spread** came from a different BTC strategy, a 30-second linear model. It earned 0.79 bps before fees. That puts the break-even fee at about 0.396 bps per side. Even this hindsight selection lost **9.21 bps** per trade at the lowest positive fee. The zero-fee scenario is a benchmark. Passive-order estimates assume every order fills.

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

- **More market regimes.** Nearly three weeks of observations cover weekdays and weekends but still only a limited set of volatility and liquidity conditions.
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
