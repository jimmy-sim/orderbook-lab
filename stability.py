"""Summarize out-of-sample signal quality by UTC day.

Daily rows are descriptive: adjacent 100 ms observations are correlated, and a
calendar day is not an independent statistical trial.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

RESULTS = Path(__file__).parent / "results"
PRODUCTS = ("BTC-USD", "ETH-USD")


def daily_product(path: Path, product: str) -> pl.DataFrame:
    return (
        pl.scan_parquet(path)
        .filter(pl.col("model") == "logit")
        .with_columns(pl.from_epoch("ts_ns", time_unit="ns").dt.date().alias("utc_day"))
        .group_by("utc_day", "horizon")
        .agg(
            pl.len().alias("samples"),
            pl.corr("pred", "y", method="spearman").alias("rank_ic"),
            ((pl.col("pred") * pl.col("y")) > 0)
            .filter((pl.col("pred") != 0) & (pl.col("y") != 0))
            .mean().alias("direction_hit"),
            (pl.col("y") == 0).mean().alias("flat_share"),
        )
        .with_columns(product=pl.lit(product))
        .select("product", "utc_day", "horizon", "samples", "rank_ic", "direction_hit", "flat_share")
        .sort("utc_day", "horizon")
        .collect()
    )


def main() -> None:
    daily = pl.concat([daily_product(RESULTS / f"predictions_{p}.parquet", p)
                       for p in PRODUCTS]).sort("product", "utc_day", "horizon")
    path = RESULTS / "daily_stability.csv"
    tmp = RESULTS / ".daily_stability.tmp"
    daily.write_csv(tmp)
    tmp.replace(path)
    print(f"wrote {daily.height} daily signal rows to {path}")


if __name__ == "__main__":
    main()
