"""One-second taker simulations by entry regime. Uses only local book recordings."""

from __future__ import annotations

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import polars as pl

from . import DATA, RESULTS
from . import costs as C
from . import features as F
from . import regimes as R

SECOND = 1_000_000_000
STRONG = 0.90
LOW_FEE = min(C.pct_to_bps(taker) for _, _, taker in C.FEE_TIERS if taker > 0)
KEYS = ["product", "rule", "volatility", "depth", "utc_hours"]


def entries(book: pl.DataFrame, product: str, resyncs=()) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Use the first tick of each UTC second. Missing exits never change the entry schedule."""
    bid, ask = pl.col("bid_px_1"), pl.col("ask_px_1")
    spread = (ask - bid) * 20_000 / (ask + bid)
    quotes = book.select(pl.when((bid > 0) & (ask >= bid) & spread.is_finite())
                         .then(spread).alias("entry_bps"))
    obs = R.observations(book, resyncs).with_columns(
        entry_bps=quotes["entry_bps"], exit_bps=quotes["entry_bps"].shift(-F.rows(1)),
    )
    labeled, limits = R.assign_regimes(obs, product)
    signals = labeled.filter(
        pl.col("ts_ns") % SECOND == 0, pl.col("imb_1") != 0, pl.col("entry_bps").is_not_null(),
    )
    # The forward label also certifies ten consecutive ticks with no resync.
    complete = pl.col("fwd_1s").is_finite() & pl.col("exit_bps").is_not_null()
    trades = signals.select(
        "ts_ns", "utc_day", "imb_1",
        pl.col("rv_30s").replace_strict(dict(enumerate(R.LEVELS["rv_30s"]))).alias("volatility"),
        pl.col("depth").replace_strict(dict(enumerate(R.LEVELS["depth"]))),
        pl.col("utc_hour").replace_strict(dict(enumerate(R.HOURS))).alias("utc_hours"),
        pl.when(complete).then(pl.col("imb_1").sign() * pl.col("fwd_1s")).alias("gross_bps"),
        pl.when(complete).then((pl.col("entry_bps") + pl.col("exit_bps")) / 2).alias("spread_bps"),
    )
    if not trades["gross_bps"].count():
        raise ValueError(f"No complete one-second trades for {product}")
    return trades.with_columns(after_spread_bps=pl.col("gross_bps") - pl.col("spread_bps")), limits


def daily_table(trades: pl.DataFrame, product: str) -> pl.DataFrame:
    """Each filter takes a subset of the same non-overlapping opportunities."""
    parts = []
    dimensions = KEYS[2:]
    gross, spread, edge = pl.col("gross_bps"), pl.col("spread_bps"), pl.col("after_spread_bps")
    for rule, sample in [("all", trades), ("strong", trades.filter(pl.col("imb_1").abs() >= STRONG))]:
        for by in [[], ["volatility"], ["depth"], ["volatility", "depth"], ["utc_hours"]]:
            stats = sample.group_by("utc_day", *by).agg(
                signals=pl.len(), trades=gross.count(), missing_exits=gross.null_count(),
                gross_bps=gross.mean(), spread_bps=spread.mean(), after_spread_bps=edge.mean(),
                net_bps=edge.mean() - 2 * LOW_FEE,
            ).with_columns(product=pl.lit(product), rule=pl.lit(rule),
                           **{key: pl.lit("all") for key in dimensions if key not in by})
            parts.append(stats)
    daily = pl.concat(parts, how="diagonal").sort(*KEYS, "utc_day")
    # Compare with the unfiltered rule on the same dates, including the same fee.
    base = daily.filter(pl.all_horizontal(pl.col(*dimensions) == "all")).select(
        "rule", "utc_day", pl.col("net_bps").alias("baseline_net_bps"))
    return daily.join(base, on=["rule", "utc_day"], how="left", validate="m:1", maintain_order="left")


def summarize(daily: pl.DataFrame) -> pl.DataFrame:
    trades = pl.col("trades")
    delta = pl.col("net_bps") - pl.col("baseline_net_bps")
    # Weight per-trade results by completed trades. Daily comparisons give each date one vote.
    means = [pl.when(trades.sum() > 0).then((pl.col(name) * trades).sum() / trades.sum()).alias(name)
             for name in ("gross_bps", "spread_bps", "after_spread_bps", "net_bps")]
    return daily.group_by(KEYS).agg(
        pl.col("signals", "trades", "missing_exits").sum(), *means,
        days_traded=pl.col("net_bps").count(), profitable_days=(pl.col("net_bps") > 0).sum(),
        days_above_baseline=(delta > 0).sum(), median_daily_lift_bps=delta.median(),
    ).with_columns(
        fee_per_side_bps=pl.lit(LOW_FEE),
        breakeven_fee_per_side_bps=pl.col("after_spread_bps") / 2,
    ).sort(KEYS)


def fee_grid(summary: pl.DataFrame) -> pl.DataFrame:
    tiers = pl.DataFrame([{"tier": name, "fee_per_side_bps": C.pct_to_bps(taker)}
                          for name, _, taker in C.FEE_TIERS])
    return (summary.select(*KEYS, "trades", "after_spread_bps").join(tiers, how="cross")
            .with_columns(net_bps=pl.col("after_spread_bps") - 2 * pl.col("fee_per_side_bps")))


def chart(summary: pl.DataFrame, path: Path) -> None:
    from matplotlib.figure import Figure
    from matplotlib.colors import CenteredNorm
    import numpy as np

    products = summary["product"].unique(maintain_order=True)
    fig = Figure(figsize=(10, 3.2 * len(products) + 1), layout="constrained")
    axes = fig.subplots(len(products), 2, squeeze=False)
    fig.suptitle(f"One-second net returns  /  Spread and {LOW_FEE:g} bps per side", fontsize=16)
    bands, depths = R.LEVELS["rv_30s"], R.LEVELS["depth"]
    for row, product in enumerate(products):
        for ax, (rule, title) in zip(axes[row], [("all", "All signals"), ("strong", "Strong signals")]):
            part = summary.filter(product=product, rule=rule, utc_hours="all")
            cells = {(r["volatility"], r["depth"]): r for r in part.iter_rows(named=True)}
            base = cells.get(("all", "all"), {}).get("net_bps")
            if base is None:
                ax.set_title(f"{title}  ·  No completed trades")
                ax.set_axis_off()
                continue
            grid = np.array([[cells.get((v, d), {}).get("net_bps") for d in depths]
                             for v in bands], dtype=float)
            lift = grid - base
            scale = max(0.001, np.nanmax(np.abs(lift), initial=0.0))
            ax.imshow(lift, cmap="RdBu", norm=CenteredNorm(halfrange=scale), aspect="auto")
            for (i, j), value in np.ndenumerate(grid):
                color = "white" if abs(lift[i, j]) > 0.6 * scale else "black"
                if np.isfinite(value):
                    n = cells[bands[i], depths[j]]["trades"]
                    ax.text(j, i - 0.12, f"{value:+.3f}", ha="center", va="center", color=color)
                    ax.text(j, i + 0.18, f"n = {n:,}", ha="center", va="center", color=color, fontsize=8)
                else:
                    ax.text(j, i, "—", ha="center", va="center")
            ax.set_title(f"{title}  ·  Baseline {base:+.3f} bps", fontsize=11)
            ax.set_xticks(range(len(depths)), depths)
            ax.set_yticks(range(len(bands)), bands)
            ax.set_ylabel(product)
    fig.supxlabel("Mean net bps per trade. Blue beats the panel baseline, red trails it. Colors scale per panel.", fontsize=10)
    fig.savefig(path, dpi=150)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--products", nargs="+", default=["BTC-USD", "ETH-USD"])
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    days, limits = [], []
    for product in dict.fromkeys(args.products):
        print(f"{product} reading recorded books", flush=True)
        trades, thresholds = entries(R.load_book(args.data, product), product, F.load_resyncs(product, args.data))
        print(f"{product} scoring {trades.height:,} signals", flush=True)
        days.append(daily_table(trades, product))
        limits.append(thresholds)
        del trades

    daily = pl.concat(days)
    summary = summarize(daily)
    tables = {"regime_costs_daily.csv": daily, "regime_costs_summary.csv": summary,
              "regime_costs_fees.csv": fee_grid(summary), "regime_costs_thresholds.csv": pl.concat(limits)}
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.write_csv(out / name)
    chart(summary, out / "regime_costs.png")
    with ZipFile(out / "regime_costs.zip", "w", compression=ZIP_DEFLATED) as archive:
        for name in [*tables, "regime_costs.png"]:
            archive.write(out / name, name)
    with pl.Config(float_precision=3):
        print(summary.filter(volatility="all", depth="all", utc_hours="all").select(
            "product", "rule", "trades", "gross_bps", "after_spread_bps", "net_bps"))
    print(f"Wrote {out / 'regime_costs.zip'}")


if __name__ == "__main__":
    main()
