# Can I trade on order book imbalance?

When there’s more bitcoin waiting at the best bid than at the best ask, does the price tend to rise?

I built a [recorder](recorder.py) to sample Coinbase’s order book every 100 ms. From November 24 to December 18, 2026, I recorded about 548 hours each of BTC-USD and ETH-USD. As BTC bid size increased relative to ask size, the [average one-second return on the midpoint](docs/figures/signal.png) rose.

The spread changed which BTC rule looked best in my [simulation](orderbook/costs.py). The five-second rule led at midpoint prices. Once I accounted for buying at the ask and selling at the bid, a 30-second rule came out ahead.

![BTC return per simulated trade. The five-second rule fell from 1.14 to 0.48 basis points after the spread. The 30-second rule fell from 0.74 to 0.67.](docs/figures/btc_spread.png)

One basis point is 0.01%. With an assumed fee of 5 basis points each way, even the 30-second rule lost 9.33 basis points per trade.

## Run it locally

The example and tests use [uv](https://github.com/astral-sh/uv#installation) and run without raw data.

```sh
uv run --frozen python -m orderbook.costs --example
uv run --frozen pytest -q
```

I used Claude Code and Codex for help with implementation, tests and documentation.

[Notebook](notebooks/project_walkthrough.ipynb) · [Research notes](docs/research.md) · [Reproduction guide](docs/running.md)
