# Running the research

The project uses [uv](https://github.com/astral-sh/uv#installation) and Python 3.12. Run these commands from the repository root.

## With the saved results

```sh
uv run --frozen python -m orderbook.costs --example
uv run --frozen pytest -q
uv run --frozen --with jupyterlab jupyter lab --ServerApp.root_dir=. notebooks/project_walkthrough.ipynb
```

The example selects BTC rules from the [saved trade summary](../examples/demo_results/cost_trades.csv). Add `ETH-USD` after `--example` for the other market. The tests and [notebook](../notebooks/project_walkthrough.ipynb) work without recordings or Coinbase credentials. The notebook checks the exported tables and builds the plots. It reads the imbalance chart from disk because the exports omit individual snapshots.

## With local recordings

I kept the original Parquet files out of Git. To rerun the historical studies, the checkout needs `data/book/`, `data/trades/` and the corresponding `data/gaps.jsonl`. A new recording covers different dates. The market condition and risk studies use data on both sides of **December 1, 2026 at 12:00 UTC**.

The [recorder](../recorder.py) reads Coinbase’s public feed. This short connection check writes to a separate directory so it cannot extend the historical sample.

```sh
uv run --frozen python recorder.py --products BTC-USD --minutes 2 --flush 30 --data data/check
```

For both markets, `uv run --frozen python recorder.py` writes to `data/` until interrupted. It stores completed files by market, UTC date and hour. It has no order entry code.

The first three commands below rebuild forecasts, daily scores and charts. The other studies each read the recordings directly.

```sh
uv run --frozen python -m orderbook.run_all
uv run --frozen python -m orderbook.stability
uv run --frozen python -m orderbook.plots
uv run --frozen python -m orderbook.regimes
uv run --frozen python -m orderbook.interaction
uv run --frozen python -m orderbook.regime_costs
uv run --frozen python -m orderbook.passive
uv run --frozen python -m orderbook.avoidance
```

Reports and predictions go to `results/`. [plots.py](../orderbook/plots.py) saves PNG and SVG charts in `results/figures/`. Each of the last five scripts creates a ZIP containing aggregate tables and a chart. The passive replay needs trade prints as well as quotes. The risk study repeats that replay internally.

## Optional macOS jobs

| Job | Install | Check | Remove |
|---|---|---|---|
| Recorder | `./recorder.sh install` | `./recorder.sh status` | `./recorder.sh uninstall` |
| Phase 1 analysis | `./automation.sh install` | `./automation.sh status` | `./automation.sh uninstall` |

Both jobs start on installation and at login. Sleep and shutdown interrupt recording. The analysis also runs at 4 am local time and writes to `logs/automation.log`. It expects recordings for both markets. The later studies run separately.
