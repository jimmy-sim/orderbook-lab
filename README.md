# Can I trade on order book imbalance?

When there’s more bitcoin waiting at the best bid than at the best ask, does the price tend to rise?

I built a [recorder](recorder.py) to sample Coinbase’s order book every 100 ms. From November 24 to December 18, 2026, I recorded about 548 hours each of BTC-USD and ETH-USD. As BTC bid size increased relative to ask size, the average one-second return on the midpoint rose.

To buy immediately, I have to pay the ask. In my [simulation](costs.py), the BTC rule with the highest gross return made 1.14 basis points per trade over five seconds. Crossing the spread left 0.48. A 30-second rule started at 0.74 and kept 0.67. Both lost money at an assumed fee of 5 basis points each way. One basis point is 0.01%.

## Run it locally

The example and tests use [uv](https://github.com/astral-sh/uv#installation) and run without raw data.

```sh
uv run --frozen python costs.py --example
uv run --frozen pytest -q
```

I used Claude Code and Codex for help with implementation, tests and documentation.

[Notebook](notebooks/project_walkthrough.ipynb) · [Research notes](docs/research.md) · [Reproduction guide](docs/running.md)
