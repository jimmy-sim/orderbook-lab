"""Replay small passive orders against local Coinbase trades. No order submission."""

from __future__ import annotations

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import polars as pl

from . import DATA, RESULTS
from . import costs
from . import features as F
from .fixed_holdout import CUTOFF_NS, CUTOFF_UTC

SECOND = 1_000_000_000
STEP = F.STEP_MS * F.NS
TICKS = F.rows(1)
BOOK = ["ts_ns", "bid_px_1", "ask_px_1", "bid_sz_1", "ask_sz_1"]
TRADES = ["ts_ns", "exch_ns", "trade_id", "taker_side", "price", "size"]
MODELS = ("front", "displayed", "through")
KEYS = ["product", "policy", "queue"]
METRICS = ["entry_half_spread_bps", "drift_to_fill_bps", "markout_1s_bps",
           "exit_half_spread_bps", "before_fees_bps"]
# Same high-volume tier as Phase 3, but only the exit pays the taker rate.
MAKER, TAKER = next((costs.pct_to_bps(m), costs.pct_to_bps(t))
                    for _, m, t in costs.FEE_TIERS if t > 0 and m == 0)


def valid_quotes(book: pl.DataFrame) -> np.ndarray:
    bid, ask, bs, az = (book[c].to_numpy() for c in BOOK[1:])
    valid = (bid > 0) & (ask > bid) & (bs > 0) & (az > 0)
    for col in (bid, ask, bs, az):
        valid &= np.isfinite(col)
    return valid


def eligible(book: pl.DataFrame, trades: pl.DataFrame, resyncs, cutoff: int):
    """Use the same complete two-second windows for all counterfactuals."""
    ts = book["ts_ns"].to_numpy()
    starts = np.flatnonzero((ts > cutoff) & (ts % (2 * SECOND) == 0))
    ends = ts[starts] + 2 * SECOND
    valid = valid_quotes(book)
    bs, az = book["bid_sz_1"].to_numpy(), book["ask_sz_1"].to_numpy()
    breaks = np.r_[0, np.cumsum((np.diff(ts) != STEP) | ~valid[1:])]
    last = np.minimum(starts + 2 * TICKS, len(ts) - 1)
    keep = valid[starts] & (ts[last] == ends) & (breaks[starts] == breaks[last])
    for lo, hi in resyncs:
        keep &= (ends < lo) | (ts[starts] > hi)
    continuous = starts[keep]
    # A trade on either side of the resting window brackets even a quiet second.
    # Any skipped ID between those prints makes inferred queue volume unreliable.
    recv = trades["ts_ns"].to_numpy()
    left = np.searchsorted(recv, ts[continuous], side="right") - 1
    right = np.searchsorted(recv, ts[continuous] + SECOND)
    bracketed = (left >= 0) & (right < len(recv))
    gaps = np.r_[0, np.cumsum(np.diff(trades["trade_id"].to_numpy()) != 1)]
    ok = continuous[bracketed][gaps[left[bracketed]] == gaps[right[bracketed]]]
    rows = ok[bs[ok] != az[ok]]
    return rows, dict(scheduled=len(starts), book_excluded=len(starts) - len(continuous),
                      tape_excluded=len(continuous) - len(ok), balanced=len(ok) - len(rows),
                      eligible=len(rows))


def first_fills(quotes: pl.DataFrame, trades: pl.DataFrame) -> pl.DataFrame:
    """First qualifying print by submission time and side for each queue assumption."""
    t = pl.col("ts_ns")
    # Local receipt controls availability. Exclude prints already made before posting.
    prints = (trades.with_columns(
        start=t - t % (2 * SECOND),
        side=pl.when(pl.col("taker_side") == "sell").then(1).otherwise(-1),
    ).filter(t > pl.col("start"), t < pl.col("start") + SECOND,
             pl.col("exch_ns") > pl.col("start"), pl.col("exch_ns") < pl.col("start") + SECOND))
    by = ["start", "side"]
    events = (prints.join(quotes, on=by, how="inner", maintain_order="left")
              .with_columns(distance=pl.col("side") * (pl.col("limit") - pl.col("price")))
              .filter(pl.col("distance") >= 0))
    through = pl.col("distance") > 0
    volume = pl.when(~through).then(pl.col("size")).otherwise(0.).cum_sum().over(by)
    # Equality exhausts the displayed queue but leaves no volume for another order.
    cleared = volume > pl.col("ahead") * (1 + 1e-12)
    return events.group_by(by).agg(
        t.min().alias("front"),
        t.filter(through | cleared).min().alias("displayed"),
        t.filter(through).min().alias("through"),
    )


def simulate_day(book: pl.DataFrame, trades: pl.DataFrame, resyncs=(), cutoff=CUTOFF_NS):
    """Compare independent quotes with and against the imbalance on identical starts."""
    book = book.unique("ts_ns", keep="first").sort("ts_ns")
    trades = trades.unique("trade_id", keep="first").sort("ts_ns", "trade_id")
    if not trades.select(pl.all_horizontal(
        pl.col("taker_side").is_in(["buy", "sell"]), pl.col("exch_ns").is_not_null(),
        *(pl.col(c).is_finite() & (pl.col(c) > 0) for c in ("price", "size")),
    ).fill_null(False).all()).item():
        raise ValueError("Invalid trade side, time, price or size")
    rows, coverage = eligible(book, trades, resyncs, cutoff)
    if not len(rows):
        return None, coverage
    ts, bid, ask, bs, az = (book[c].to_numpy() for c in BOOK)
    mid = (bid + ask) / 2
    quotes = pl.concat([
        pl.DataFrame(dict(start=ts[rows], row=rows, side=np.full(len(rows), side, dtype=np.int32),
                          limit=price[rows], ahead=size[rows]))
        for side, price, size in [(1, bid, bs), (-1, ask, az)]
    ])
    fills = quotes.join(first_fills(quotes, trades), on=["start", "side"], how="left")
    i = fills["row"].to_numpy()
    sign = fills["side"].to_numpy()
    limit = fills["limit"].to_numpy()
    aligned = (bs[i] > az[i]) == (sign == 1)
    results = []
    for model in MODELS:
        filled = fills[model].is_not_null().to_numpy()
        # First sampled midpoint at or after receipt, then exactly ten ticks later.
        when = fills[model].fill_null(fills["start"]).to_numpy()
        hit = i + (when - ts[i] + STEP - 1) // STEP
        end = hit + TICKS
        exit_px = np.where(sign == 1, bid[end], ask[end])

        def move(a, b):
            return pl.Series(sign * 1e4 * np.log(b / a)).set(pl.Series(~filled), None)

        results.append(pl.DataFrame({
            "start": ts[i], "policy": np.where(aligned, "aligned", "opposite"),
            "queue": model, "filled": filled,
            "entry_half_spread_bps": move(limit, mid[i]),
            "drift_to_fill_bps": move(mid[i], mid[hit]),
            "markout_1s_bps": move(mid[hit], mid[end]),
            "exit_half_spread_bps": move(exit_px, mid[end]),
            "before_fees_bps": move(limit, exit_px),
        }))
    return pl.concat(results), coverage


def daily_stats(orders: pl.DataFrame, product: str, day: str) -> pl.DataFrame:
    return (orders.group_by("policy", "queue").agg(
        quotes=pl.len(), fills=pl.col("filled").sum(),
        adverse=(pl.col("markout_1s_bps") < 0).sum(),
        *[pl.col(c).mean() for c in METRICS],
    ).with_columns(product=pl.lit(product), utc_day=pl.lit(day))
        .select(*KEYS, "utc_day", "quotes", "fills", "adverse", *METRICS).sort(KEYS))


def summarize(daily: pl.DataFrame) -> pl.DataFrame:
    count = pl.col("fills")
    return (daily.group_by(KEYS).agg(
        days=pl.len(), quotes=pl.col("quotes").sum(), fills=count.sum(),
        adverse=pl.col("adverse").sum(),
        *[pl.when(count.sum() > 0).then((pl.col(c) * count).sum() / count.sum()).alias(c)
          for c in METRICS],
    ).with_columns(
        fill_rate=count / pl.col("quotes"),
        adverse_share=pl.when(count > 0).then(pl.col("adverse") / count),
    ).sort(KEYS))


def fee_grid(summary: pl.DataFrame) -> pl.DataFrame:
    tiers = pl.DataFrame([dict(tier=name, maker_bps=costs.pct_to_bps(m), taker_bps=costs.pct_to_bps(t))
                          for name, m, t in costs.FEE_TIERS])
    net = pl.col("before_fees_bps") - pl.col("maker_bps") - pl.col("taker_bps")
    return (summary.select(*KEYS, "quotes", "fills", "fill_rate", "before_fees_bps")
            .join(tiers, how="cross").with_columns(
                net_per_fill_bps=net, net_per_quote_bps=(net * pl.col("fill_rate")).fill_null(0.)))


def recording_days(data: Path, product: str, first_day: str):
    """Read only one product and UTC date at a time."""
    root = data / "book" / f"product={product}"
    days = sorted(d for d in root.glob("date=*") if d.name[5:] >= first_day)
    for folder in days:
        day = folder.name[5:]
        print(f"{product}  {day}", flush=True)
        book_files = sorted(folder.glob("hour=*/part-*.parquet"))
        trade_files = sorted((data / "trades" / root.name / folder.name).glob("hour=*/part-*.parquet"))
        if not book_files:
            continue
        book = pl.read_parquet(book_files, columns=BOOK, hive_partitioning=False)
        if trade_files:
            trades = pl.read_parquet(trade_files, columns=TRADES, hive_partitioning=False)
        else:
            trades = pl.DataFrame(schema=dict(ts_ns=pl.Int64, exch_ns=pl.Int64, trade_id=pl.Int64,
                                              taker_side=pl.String, price=pl.Float64, size=pl.Float64))
        yield day, book, trades
        del book, trades


def replay(data: Path, product: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    resyncs = F.load_resyncs(product, data)
    daily, coverage = [], []
    for day, book, trades in recording_days(data, product, CUTOFF_UTC[:10]):
        orders, counts = simulate_day(book, trades, resyncs)
        coverage.append(dict(product=product, utc_day=day, **counts))
        if orders is not None:
            daily.append(daily_stats(orders, product, day))
        del book, trades, orders
    if not daily:
        raise ValueError(f"No usable {product} windows. Check book and trades under {data} after {CUTOFF_UTC}.")
    return pl.concat(daily), pl.DataFrame(coverage)


def chart(summary: pl.DataFrame, path: Path) -> None:
    from matplotlib.figure import Figure

    products = summary["product"].unique(maintain_order=True)
    fig = Figure(figsize=(11, 3.1 * len(products) + 0.8), layout="constrained")
    axes = fig.subplots(len(products), 3, squeeze=False)
    for row, product in enumerate(products):
        for ax, field, title in zip(axes[row], ["fill_rate", "markout_1s_bps", "before_fees_bps"],
                                    ["Fill rate (%)", "One-second markout (bps)", "Before fees (bps / fill)"]):
            for policy, color in [("aligned", "#176B87"), ("opposite", "#C75C2B")]:
                part = summary.filter(product=product, policy=policy)
                values = dict(zip(part["queue"], part[field]))
                y = np.array([values[m] for m in MODELS], dtype=float)
                ax.plot(MODELS, y * 100 if field == "fill_rate" else y, "o-", label=policy, color=color)
            ax.axhline(0, linewidth=0.8, color="#334155")
            ax.grid(axis="y", alpha=0.2)
            ax.set_title(title)
            ax.spines[["top", "right"]].set_visible(False)
        axes[row, 0].set_ylabel(product)
    axes[0, 0].legend(frameon=False, loc="best")
    fig.suptitle("Passive entry and market exit by queue assumption", fontsize=15)
    fig.savefig(path, dpi=140)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--products", nargs="+", default=["BTC-USD", "ETH-USD"])
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    days, coverage = zip(*(replay(args.data, p) for p in dict.fromkeys(args.products)))
    daily = pl.concat(days)
    summary = summarize(daily)
    fees = fee_grid(summary)
    tables = {"passive_daily.csv": daily, "passive_summary.csv": summary,
              "passive_fees.csv": fees, "passive_coverage.csv": pl.concat(coverage)}
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.write_csv(out / name)
    chart(summary, out / "passive.png")
    with ZipFile(out / "passive.zip", "w", compression=ZIP_DEFLATED) as archive:
        for name in [*tables, "passive.png"]:
            archive.write(out / name, name)
    with pl.Config(float_precision=4, tbl_rows=-1):
        print(f"Modeled fees in bps  ·  maker {MAKER:g}  /  taker {TAKER:g}")
        print(fees.filter(maker_bps=MAKER, taker_bps=TAKER).select(
            *KEYS, "quotes", "fills", "fill_rate", "net_per_fill_bps", "net_per_quote_bps"))
    print(f"Wrote {out / 'passive.zip'}")


if __name__ == "__main__":
    main()
