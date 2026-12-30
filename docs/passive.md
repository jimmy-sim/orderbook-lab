# Would a resting order have filled?

I simulated buying at the bid or selling at the ask to save the cost of crossing the spread. Another trader has to accept that price. A bid can sit untouched as the market rises and fill just before it falls.

The [replay](../orderbook/passive.py) uses recorded trades to estimate which orders might have filled. Coinbase reports the total size at a price. I can’t see an individual order’s place in line, so I tried three assumptions.

| Queue | Evidence for a fill |
|---|---|
| Front | The first opposing trade at the limit price or beyond it |
| Displayed | Opposing trades use up more than the visible size ahead, or a trade goes through the limit |
| Through | An opposing trade prints below a bid or above an ask |

For example, suppose I bid at 100 USD behind 2 BTC. A sale of 1 BTC at that price fills the front model. Another 1 BTC uses up the visible queue. A further sale at 100 USD fills the displayed model. The through model waits for a sale below 100 USD.

## Results

My main comparison assumes the order joins the larger queue behind all displayed size. For each simulated fill I measured the signed midpoint move over the next second, called the markout. A negative move counts as adverse. The last three columns are basis points per fill, with no entry fee and a 5 basis point exit fee.

| Market | Quotes | Fills | Fill rate | Adverse | Markout | Before fees | Net |
|---|---:|---:|---:|---:|---:|---:|---:|
| BTC | 656,953 | 176,146 | 26.8% | 59.1% | −0.478 | −0.825 | −5.825 |
| ETH | 652,422 | 122,758 | 18.8% | 54.1% | −0.289 | −1.204 | −6.204 |

![Estimated fill rates and returns for the aligned policy under each queue assumption](figures/passive_queue.png)

The [12 combinations](../examples/demo_results/passive_summary.csv) all lost money on average before fees. Even the best case, posting on the larger side at the front of the BTC queue, lost 0.172 basis points per fill.

## How I counted fills

At each even UTC second after December 1, 2026 at 12:00 UTC, I compared two policies independently. **Aligned** bids if bid size is larger and offers if ask size is larger. **Opposite** takes the other side. I skipped ties.

I kept the original limit price and reduced the queue ahead only for executions. A taker sale can fill a bid and a taker purchase can fill an ask. A quote disappearing is insufficient evidence. Both the exchange and local receipt times must fall strictly inside the one-second order window. This rejects delayed trades from before submission but can miss genuine fills.

I assigned the limit price at the first qualifying trade, even if the trade went through it. The first book sample at or after local receipt gives the reference midpoint. Ten ticks later I sold at the bid or bought back at the ask. This schedule keeps positions from overlapping.

## Which observations counted?

I deduplicated snapshots by scheduled time and trades by ID within each market and UTC date. I used the same retrospective checks for both policies and all three queue assumptions.

| Column in `passive_coverage.csv` | Meaning |
|---|---|
| `scheduled` | Observed snapshots at potential submission times |
| `book_excluded` | Missing 100 ms tick, invalid quote or size, logged book resync, or incomplete two-second window within the date |
| `tape_excluded` | No trade at or before submission or at or after expiry that day, or a break in consecutive trade IDs between those prints |
| `balanced` | Remaining observations with equal bid and ask sizes |
| `eligible` | Remaining submissions per policy and queue model |

The last four counts sum to the first. A quiet second bracketed by consecutive trades counts as an opportunity with no fill. Whole periods with no book snapshots never enter the schedule.

## Return per fill

All components are log changes in basis points. Drift measures the move from submission to the reference midpoint. Markout measures the next second. Positive values favor the position.

```text
before fees = entry half-spread + drift + markout − exit half-spread
net per fill = before fees − maker fee − taker fee
net per quote = total net return across fills / submitted quotes
```

I weighted [daily means](../examples/demo_results/passive_daily.csv) by fill count. A group with no fills has no per-fill mean. The [fee table](../examples/demo_results/passive_fees.csv) uses six scenarios from [costs.py](../orderbook/costs.py).

I assumed negligible order size, immediate placement and cancellation, and the ability to short. I can’t recover cancellations ahead of an order or hidden liquidity. The timing also differs from the one-second taker study, so the difference in returns cannot be attributed to entry method alone.

[Filtering risky orders](avoidance.md) · [Research notes](research.md)
