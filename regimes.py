"""Explore when top-of-book imbalance predicts the one-second mid-price return.

Run independently with uv run --frozen python regimes.py. Only the five
top-of-book columns are needed. No training, network or trade files required.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import polars as pl

import features as F
from fixed_holdout import CUTOFF_NS, CUTOFF_UTC

RESULTS = Path(__file__).parent / "results"
LEVELS = {"rv_30s": ("quiet", "medium", "volatile"),
          "depth": ("thin", "medium", "deep")}
HOURS = ("00–06", "06–12", "12–18", "18–24")
KEYS = ["product", "dimension", "regime"]


def load_book(root: Path, product: str) -> pl.DataFrame:
    files = sorted((root / "book" / f"product={product}").glob("date=*/hour=*/part-*.parquet"))
    if not files:
        raise ValueError(f"No book recordings for {product} under {root}")
    return (
        pl.scan_parquet(files, hive_partitioning=False)
        .select("ts_ns", "bid_px_1", "ask_px_1", "bid_sz_1", "ask_sz_1")
        .unique("ts_ns", keep="first").sort("ts_ns").collect()
    )


def observations(book: pl.DataFrame, resyncs=()) -> pl.DataFrame:
    """Sorted unique snapshots. Require uninterrupted 100 ms steps in both windows."""
    ts = pl.col("ts_ns")
    bid, ask = pl.col("bid_sz_1"), pl.col("ask_sz_1")
    logmid = ((pl.col("bid_px_1") + pl.col("ask_px_1")) / 2).log()
    seg = pl.col("seg")
    # Add a boundary even for a single missed tick. The recorder uses a fixed grid.
    segmented = F.add_segments(book, resyncs).select(
        ts, logmid.alias("logmid"), (bid + ask).alias("depth"),
        ((bid - ask) / (bid + ask)).alias("imb_1"),
        ((seg.diff() != 0) | (ts.diff() != F.STEP_MS * F.NS))
        .fill_null(False).cast(pl.Int32).cum_sum().alias("seg"),
    )
    mid = pl.col("logmid")
    back, ahead = F.rows(30), F.rows(1)
    return segmented.select(
        "ts_ns", "depth", "imb_1",
        pl.when(seg == seg.shift(back))
        .then((mid.diff() * 1e4).rolling_std(back)).alias("rv_30s"),
        pl.when(seg == seg.shift(-ahead))
        .then((mid.shift(-ahead) - mid) * 1e4).alias("fwd_1s"),
    )


def assign_regimes(df: pl.DataFrame, product: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Label post-cutoff rows using entry information, including rows with missing exits."""
    valid = df.filter(pl.all_horizontal(pl.col("depth", "rv_30s", "imb_1").is_finite()),
                      pl.col("depth") > 0)
    ts = pl.col("ts_ns")
    # Calibration uses predictors only. No forward-return availability filter here.
    prior = valid.filter(ts < CUTOFF_NS)
    later = valid.filter(ts > CUTOFF_NS)
    if not prior.height or not later.height:
        raise ValueError(f"{product} needs valid 30 s histories before and scored rows after {CUTOFF_UTC}")
    limits, labels = [], []
    for column in LEVELS:
        lo, hi = (prior[column].quantile(q, interpolation="linear") for q in (1 / 3, 2 / 3))
        limits.append(dict(product=product, dimension=column, cutoff_utc=CUTOFF_UTC,
                           calibration_samples=prior.height, lower=lo, upper=hi))
        x = pl.col(column)
        labels.append(pl.when(x <= lo).then(0).when(x <= hi).then(1).otherwise(2)
                      .cast(pl.UInt8).alias(column))
    time = ts.cast(pl.Datetime("ns", "UTC"))
    labeled = later.with_columns(time.dt.date().alias("utc_day"),
                                 (time.dt.hour() // 6).cast(pl.UInt8).alias("utc_hour"), *labels)
    return labeled, pl.DataFrame(limits)


def classify(df: pl.DataFrame, product: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    labeled, limits = assign_regimes(df, product)
    scored = labeled.filter(pl.col("fwd_1s").is_finite())
    if not scored.height:
        raise ValueError(f"{product} needs scored rows after {CUTOFF_UTC}")
    return scored.select("imb_1", "fwd_1s", "utc_day", "utc_hour", *LEVELS), limits


def daily_scores(df: pl.DataFrame, product: str) -> pl.DataFrame:
    signal, move = pl.col("imb_1"), pl.col("fwd_1s")
    frames = []
    for dimension, names in {**LEVELS, "utc_hour": HOURS}.items():
        groups = df.group_by("utc_day", dimension).agg(
            samples=pl.len(),
            rank_ic=pl.corr(signal, move, method="spearman").fill_nan(None),
            direction_hit=((signal * move) > 0).filter((signal != 0) & (move != 0)).mean(),
            flat_share=(move == 0).mean(),
        ).sort(dimension, "utc_day")
        frames.append(groups.with_columns(
            product=pl.lit(product), dimension=pl.lit(dimension),
            regime=pl.col(dimension).replace_strict(dict(enumerate(names))),
        ).select(*KEYS, "utc_day", "samples", "rank_ic", "direction_hit", "flat_share"))
    return pl.concat(frames)


def summarize(daily: pl.DataFrame) -> pl.DataFrame:
    ic = pl.col("rank_ic")
    return daily.group_by(KEYS, maintain_order=True).agg(
        samples=pl.col("samples").sum(), days_with_ic=ic.count(), positive_days=(ic > 0).sum(),
        median_ic=ic.median(), median_hit=pl.col("direction_hit").median(),
        median_flat=pl.col("flat_share").median(),
    )


def chart(daily: pl.DataFrame, path: Path) -> None:
    from matplotlib.figure import Figure

    products = daily["product"].unique(maintain_order=True)
    fig = Figure(figsize=(11, 2.8 * len(products) + 1), layout="constrained")
    axes = fig.subplots(len(products), 3, squeeze=False, sharey=True)
    fig.suptitle("One-second imbalance signal by market condition", fontsize=16)
    fig.supxlabel("Each dot represents one UTC date. Black bars mark daily medians.", fontsize=10)
    cols = [("rv_30s", "Trailing 30 s volatility", LEVELS["rv_30s"]),
            ("depth", "Displayed depth", LEVELS["depth"]),
            ("utc_hour", "UTC hours", HOURS)]
    for row, product in enumerate(products):
        axes[row, 0].set_ylabel(f"{product}\nDaily rank IC")
        for ax, (dim, title, labels) in zip(axes[row], cols):
            if row == 0:
                ax.set_title(title)
            ax.axhline(0, lw=0.8, color="grey")
            ax.grid(axis="y", alpha=0.18)
            part = daily.filter(product=product, dimension=dim)
            for i, label in enumerate(labels):
                values = part.filter(regime=label)["rank_ic"].drop_nulls()
                if len(values):
                    ax.scatter([i] * len(values), values, s=24, alpha=0.48, color="tab:blue")
                    ax.hlines(values.median(), i - 0.18, i + 0.18, color="black", lw=2)
            ax.set_xticks(range(len(labels)), labels, fontsize=9)
            ax.set_xlim(-0.5, len(labels) - 0.5)
    fig.savefig(path, dpi=150)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=F.DATA)
    parser.add_argument("--products", nargs="+", default=["BTC-USD", "ETH-USD"])
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    days, thresholds = [], []
    for product in dict.fromkeys(args.products):
        print(f"{product} reading recorded books", flush=True)
        df = observations(load_book(args.data, product), F.load_resyncs(product, args.data))
        scored, limits = classify(df, product)
        del df
        print(f"{product} scoring {scored.height:,} observations", flush=True)
        days.append(daily_scores(scored, product))
        thresholds.append(limits)
        del scored

    daily = pl.concat(days)
    summary = summarize(daily)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    daily.write_csv(out / "regime_daily.csv")
    summary.write_csv(out / "regime_summary.csv")
    pl.concat(thresholds).write_csv(out / "regime_thresholds.csv")
    chart(daily, out / "regimes.png")
    with ZipFile(out / "regimes.zip", "w", compression=ZIP_DEFLATED) as archive:
        for name in ("regime_daily.csv", "regime_summary.csv", "regime_thresholds.csv", "regimes.png"):
            archive.write(out / name, name)
    with pl.Config(tbl_rows=30, float_precision=3):
        print(summary.select(*KEYS, "days_with_ic", "median_ic"))
    print(f"Wrote {out / 'regimes.zip'}")


if __name__ == "__main__":
    main()
