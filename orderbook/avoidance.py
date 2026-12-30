"""Test a frozen pre-quote adverse selection filter on the Phase 4 passive replay."""

from __future__ import annotations

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import DATA, RESULTS
from . import costs
from . import features as F
from . import passive as P
from .fixed_holdout import CUTOFF_NS, CUTOFF_UTC

FEATURES = ["imbalance_abs", "log_depth", "log1p_spread_bps",
            "signed_move_1s", "volatility_1s", "missing_history"]
QUANTILE = 0.75
FEE = P.MAKER + P.TAKER
GROUPS = ["product", "queue", "group"]
TOTALS = ["opportunities", "quotes", "fills", "adverse", "markout_sum", "before_fees_sum",
          "random_before_fees_sum", "random_net_sum"]


def predictors(book: pl.DataFrame, starts: pl.Series, resyncs=()) -> pl.DataFrame:
    """Only the submission snapshot and the ten preceding ticks are visible."""
    book = book.unique("ts_ns", keep="first").sort("ts_ns")
    ts, bid, ask, bs, az = (book[c].to_numpy() for c in P.BOOK)
    t = starts.to_numpy()
    i = np.searchsorted(ts, t)
    if (i == len(ts)).any() or not np.array_equal(ts[i], t):
        raise ValueError("Missing submission snapshot")
    size = bs[i] + az[i]
    sign = np.sign(bs[i] - az[i])
    mid = (bid + ask) / 2
    lag = np.arange(P.TICKS, -1, -1)
    window = np.maximum(i[:, None] - lag, 0)
    exact = ts[window] == t[:, None] - lag * P.STEP
    usable = (exact & P.valid_quotes(book)[window]).all(axis=1)
    for lo, hi in resyncs:
        usable &= (t < lo) | (t - P.SECOND > hi)
    # Keep the opportunity even at a recording boundary, without bridging the gap.
    history = np.where(usable[:, None], mid[window], 1.)
    moves = np.diff(np.log(history), axis=1) * 10_000
    return pl.DataFrame({
        "start": starts,
        "imbalance_abs": np.abs(bs[i] - az[i]) / size,
        "log_depth": np.log(size),
        "log1p_spread_bps": np.log1p((ask[i] - bid[i]) * 10_000 / mid[i]),
        "signed_move_1s": sign * moves.sum(axis=1),
        "volatility_1s": moves.std(axis=1, ddof=1),
        "missing_history": (~usable).astype(float),
    })


def score(sample: pl.DataFrame, product: str) -> tuple[pl.DataFrame, dict]:
    """One risk score per aligned quote, shared by all three queue scenarios."""
    start = pl.col("start")
    train = sample.filter(start + 2 * P.SECOND < CUTOFF_NS)
    test = sample.filter(start > CUTOFF_NS)
    fills = train.filter(pl.col("markout_1s_bps").is_not_null())
    if not test.height or not fills.height:
        raise ValueError(f"{product} needs earlier fills and later quotes around {CUTOFF_UTC}")
    y = (fills["markout_1s_bps"] < 0).to_numpy()
    if y.all() or not y.any():
        raise ValueError(f"{product} needs both adverse and non-adverse training fills")
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    model.fit(fills.select(FEATURES).to_numpy(), y)

    def risk(frame):
        return model.predict_proba(frame.select(FEATURES).to_numpy())[:, 1]

    # Calibrate on all historical opportunities, including orders that never filled.
    threshold = float(np.quantile(risk(train), QUANTILE))
    scores = risk(test)
    keep = scores <= threshold
    observed = test["markout_1s_bps"].is_not_null().to_numpy()
    outcomes = test["markout_1s_bps"].to_numpy()[observed] < 0
    info = dict(product=product, cutoff_utc=CUTOFF_UTC, train_quotes=train.height,
                train_fills=len(y), train_adverse_share=float(y.mean()), threshold=threshold,
                test_quotes=test.height, test_fills=len(outcomes),
                test_auc=roc_auc_score(outcomes, scores[observed]) if len(np.unique(outcomes)) == 2 else None,
                **dict(zip(FEATURES, model[-1].coef_[0].tolist())))
    return test.select("start").with_columns(keep=pl.Series(keep)), info


def daily_totals(orders: pl.DataFrame, product: str) -> pl.DataFrame:
    """Expected random-selection returns match the number of quotes on each date."""
    rows = []
    for (day, queue), part in orders.group_by("utc_day", "queue"):
        n = part.height
        filled = part["filled"].to_numpy()
        keep = part["keep"].to_numpy()
        gross = part["before_fees_bps"].fill_null(0).to_numpy()
        mark = part["markout_1s_bps"].fill_null(0).to_numpy()
        for group, mask in [("all", np.ones(n, bool)), ("kept", keep), ("skipped", ~keep)]:
            fraction = mask.mean()
            rows.append(dict(product=product, utc_day=day, queue=queue, group=group,
                             opportunities=n, quotes=int(mask.sum()), fills=int(filled[mask].sum()),
                             adverse=int((mark[mask] < 0).sum()), markout_sum=float(mark[mask].sum()),
                             before_fees_sum=float(gross[mask].sum()),
                             random_before_fees_sum=float(gross.sum() * fraction),
                             random_net_sum=float((gross.sum() - FEE * filled.sum()) * fraction)))
    return pl.DataFrame(rows).sort(*GROUPS, "utc_day")


def metrics(totals: pl.DataFrame) -> pl.DataFrame:
    n, q, f = (pl.col(c) for c in ("opportunities", "quotes", "fills"))
    gross = pl.col("before_fees_sum")
    net = gross - FEE * f
    return totals.with_columns(
        quote_share=q / n,
        fill_rate=pl.when(q > 0).then(f / q),
        adverse_share=pl.when(f > 0).then(pl.col("adverse") / f),
        markout_1s_bps=pl.when(f > 0).then(pl.col("markout_sum") / f),
        before_fees_per_fill_bps=pl.when(f > 0).then(gross / f),
        net_per_fill_bps=pl.when(f > 0).then(net / f),
        net_per_quote_bps=pl.when(q > 0).then(net / q),
        before_fees_per_opportunity_bps=gross / n,
        net_per_opportunity_bps=net / n,
        random_net_per_opportunity_bps=pl.col("random_net_sum") / n,
        lift_before_fees_bps=(gross - pl.col("random_before_fees_sum")) / n,
        lift_net_bps=(net - pl.col("random_net_sum")) / n,
    )


def summarize(daily: pl.DataFrame) -> pl.DataFrame:
    return metrics(daily.group_by(GROUPS).agg(
        pl.col(TOTALS).sum(), days=pl.len(),
        days_beating_random=(pl.col("lift_net_bps") > 0).sum(),
        profitable_days=(pl.col("net_per_opportunity_bps") > 0).sum(),
    ).sort(GROUPS))


def replay(data: Path, product: str) -> tuple[pl.DataFrame, dict]:
    resyncs = F.load_resyncs(product, data)
    samples, outcomes = [], []
    for day, book, trades in P.recording_days(data, product, ""):
        orders, _ = P.simulate_day(book, trades, resyncs, cutoff=0)
        if orders is None:
            continue
        aligned = orders.filter(policy="aligned")
        primary = aligned.filter(queue="displayed").select("start", "markout_1s_bps")
        x = predictors(book, primary["start"], resyncs)
        samples.append(x.with_columns(primary["markout_1s_bps"]))
        future = aligned.filter(pl.col("start") > CUTOFF_NS)
        if future.height:
            outcomes.append(future.select("start", "queue", "filled", "markout_1s_bps", "before_fees_bps")
                            .with_columns(utc_day=pl.lit(day)))
        del orders, book, trades
    if not samples:
        raise ValueError(f"No usable {product} windows under {data}")
    decisions, info = score(pl.concat(samples).sort("start"), product)
    test = pl.concat(outcomes).join(decisions, on="start", validate="m:1")
    if test.height != len(P.MODELS) * decisions.height:
        raise ValueError(f"Incomplete queue comparisons for {product}")
    return metrics(daily_totals(test, product)), info


def chart(summary: pl.DataFrame, path: Path) -> None:
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10, 4), layout="constrained")
    axes = fig.subplots(1, 3)
    stats = [("adverse_share", "Adverse fills (%)"), ("markout_1s_bps", "One-second markout (bps)"),
             ("net_per_opportunity_bps", "Net bps per opportunity")]
    primary = summary.filter(queue="displayed").sort("product")
    names = primary["product"].unique(maintain_order=True)
    x = np.arange(len(names))
    for ax, (col, title) in zip(axes, stats):
        groups = [("all", "All", "#587383"), ("kept", "Kept", "#087D76")]
        if col == "net_per_opportunity_bps":
            groups.append(("kept", "Random", "#D18A43"))
        for j, (group, label, color) in enumerate(groups):
            key = "random_net_per_opportunity_bps" if label == "Random" else col
            values = primary.filter(group=group)[key].to_numpy()
            if col == "adverse_share":
                values = values * 100
            ax.bar(x + (j - (len(groups) - 1) / 2) * .26, values, .24, color=color, label=label)
        ax.axhline(0, color="#334155", lw=.8)
        ax.set_xticks(x, names)
        ax.set_title(title)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("Adverse selection filter  /  Aligned orders behind displayed size", fontsize=14)
    fig.legend(*axes[-1].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(path, dpi=150)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--products", nargs="+", default=["BTC-USD", "ETH-USD"])
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    results, models = zip(*(replay(args.data, p) for p in dict.fromkeys(args.products)))
    daily = pl.concat(results)
    summary = summarize(daily)
    tables = {"avoidance_daily.csv": daily, "avoidance_summary.csv": summary,
              "avoidance_models.csv": pl.DataFrame(list(models), infer_schema_length=None)}
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.write_csv(out / name)
    chart(summary, out / "avoidance.png")
    with ZipFile(out / "avoidance.zip", "w", compression=ZIP_DEFLATED) as archive:
        for name in [*tables, "avoidance.png"]:
            archive.write(out / name, name)
    with pl.Config(float_precision=4):
        print(f"Displayed queue, {FEE:g} bps total fees per fill")
        print(summary.filter(queue="displayed").select(
            "product", "group", "quotes", "fills", "adverse_share", "markout_1s_bps",
            "net_per_opportunity_bps", "lift_net_bps"))
    print(f"Wrote {out / 'avoidance.zip'}")


if __name__ == "__main__":
    main()
