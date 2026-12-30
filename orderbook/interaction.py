"""Compare the one-second imbalance signal by displayed depth within volatility bands."""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import polars as pl

from . import DATA, RESULTS
from . import features as F
from . import regimes as R

BANDS = R.LEVELS["rv_30s"]
ONE_HOUR = F.rows(3600)
# A single band measures the depth gap. A pair measures how that gap changes.
COMPARISONS = [(b, None) for b in BANDS] + [(hi, lo) for lo, hi in combinations(BANDS, 2)]


def daily_cells(scored: pl.DataFrame, product: str) -> pl.DataFrame:
    """Compute rank correlations inside each observed cell, including flat returns."""
    signal, move = pl.col("imb_1"), pl.col("fwd_1s")
    return (
        scored.group_by("utc_day", "rv_30s", "depth").agg(
            samples=pl.len(),
            rank_ic=pl.corr(signal, move, method="spearman").fill_nan(None),
            direction_hit=((signal * move) > 0).filter((signal != 0) & (move != 0)).mean(),
            flat_share=(move == 0).mean(),
        )
        .sort("utc_day", "rv_30s", "depth")
        .select(
            pl.lit(product).alias("product"), "utc_day",
            pl.col("rv_30s").replace_strict(dict(enumerate(BANDS))).alias("volatility"),
            pl.col("depth").replace_strict(dict(enumerate(R.LEVELS["depth"]))),
            "samples", "rank_ic", "direction_hit", "flat_share",
        )
    )


def daily_comparisons(cells: pl.DataFrame) -> pl.DataFrame:
    """Pair within a market and UTC date before taking any medians."""
    rows = []
    for (product, day), part in cells.group_by("product", "utc_day", maintain_order=True):
        scores = {(r["volatility"], r["depth"]): r for r in part.iter_rows(named=True)}
        gaps = {}
        for band in BANDS:
            deep = scores.get((band, "deep"))
            thin = scores.get((band, "thin"))
            if deep and thin and deep["rank_ic"] is not None and thin["rank_ic"] is not None:
                gaps[band] = deep["rank_ic"] - thin["rank_ic"], min(deep["samples"], thin["samples"])
        for band, reference in COMPARISONS:
            value, count = gaps.get(band, (None, None))
            if reference:
                if reference in gaps and value is not None:
                    other, other_count = gaps[reference]
                    value, count = value - other, min(count, other_count)
                else:
                    value, count = None, None
            rows.append({
                "product": product, "utc_day": day,
                "measure": "interaction" if reference else "depth_gap",
                "comparison": f"{band} - {reference}" if reference else band,
                "delta_ic": value, "min_cell_samples": count,
            })
    return pl.DataFrame(rows, schema_overrides={"delta_ic": pl.Float64, "min_cell_samples": pl.Int64})


def summarize(pairs: pl.DataFrame) -> pl.DataFrame:
    delta = pl.col("delta_ic")
    supported = delta.filter(pl.col("min_cell_samples") >= ONE_HOUR)
    return pairs.group_by("product", "measure", "comparison", maintain_order=True).agg(
        paired_days=delta.count(), positive_days=(delta > 0).sum(), median_delta_ic=delta.median(),
        days_1h=supported.count(), positive_days_1h=(supported > 0).sum(),
        median_delta_ic_1h=supported.median(),
    )


def chart(pairs: pl.DataFrame, path: Path) -> None:
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    products = pairs["product"].unique(maintain_order=True)
    fig = Figure(figsize=(10, 3.2 * len(products) + 1), layout="constrained")
    axes = fig.subplots(len(products), 1, squeeze=False, sharex=True)
    fig.suptitle("One-second imbalance signal  /  Daily differences in rank IC", fontsize=15)
    for ax, product in zip(axes[:, 0], products):
        ax.set_title(product, loc="left", weight="bold")
        ax.axvline(0, color="#495966", lw=1)
        ax.axhline(2.5, color="#bcc8cb", lw=0.8)
        labels = []
        part = pairs.filter(product=product)
        for i, name in enumerate(part["comparison"].unique(maintain_order=True)):
            day = part.filter(comparison=name).drop_nulls("delta_ic")
            labels.append(("Depth gap   " if i < len(BANDS) else "Change   ") + name)
            if day.is_empty():
                ax.text(0.02, i, "No paired dates", transform=ax.get_yaxis_transform(), va="center")
                continue
            colors = ["#06796e" if n >= ONE_HOUR else "#a7b3c0" for n in day["min_cell_samples"]]
            ax.scatter(day["delta_ic"], [i] * day.height, color=colors, alpha=0.72, s=32)
            ax.vlines(day["delta_ic"].median(), i - 0.26, i + 0.26, color="black", lw=2)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.grid(axis="x", alpha=0.15)
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=9)
    axes[0, 0].legend(handles=[
        Line2D([], [], marker="o", ls="", color="#06796e", label="≥ 1 h per group"),
        Line2D([], [], marker="o", ls="", color="#a7b3c0", label="Less coverage"),
        Line2D([], [], marker="|", ms=13, mew=2, ls="", color="black", label="All-date median"),
    ], loc="lower right", bbox_to_anchor=(1, 1), frameon=False, ncol=3, fontsize=9)
    fig.supxlabel("Depth gap = deep IC − thin IC. Change compares two gaps on the same UTC date.", fontsize=10)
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
        observations = R.observations(R.load_book(args.data, product), F.load_resyncs(product, args.data))
        scored, thresholds = R.classify(observations, product)
        del observations
        print(f"{product} scoring {scored.height:,} observations", flush=True)
        days.append(daily_cells(scored, product))
        limits.append(thresholds)
        del scored

    cells = pl.concat(days)
    pairs = daily_comparisons(cells)
    summary = summarize(pairs)
    tables = {"interaction_cells.csv": cells, "interaction_daily.csv": pairs,
              "interaction_summary.csv": summary, "interaction_thresholds.csv": pl.concat(limits)}
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.write_csv(out / name)
    chart(pairs, out / "interaction.png")
    with ZipFile(out / "interaction.zip", "w", compression=ZIP_DEFLATED) as archive:
        for name in [*tables, "interaction.png"]:
            archive.write(out / name, name)
    with pl.Config(tbl_rows=30, float_precision=3):
        print(summary.select("product", "comparison", "paired_days", "positive_days", "median_delta_ic"))
    print(f"Wrote {out / 'interaction.zip'}")


if __name__ == "__main__":
    main()
