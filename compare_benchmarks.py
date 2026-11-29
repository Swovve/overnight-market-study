"""Compare candidate daytime quote sources on the pilot day.

The plan divides each stock's overnight spread by its regular-hours spread.
This prints that regular-hours spread from two sources side by side, so the
choice between them is made on evidence before registration:

  XNAS.ITCH   Nasdaq's own best bid and ask (one venue, fully documented)
  EQUS.MINI   Databento's blended best bid and ask (several venues, not itemised)

Uses September 23, 2026 only, which is outside every study window.

Usage
-----
    python compare_benchmarks.py          # shows the price, downloads nothing
    python compare_benchmarks.py --buy
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

import measures
import pilot
import study_data as sd

CANDIDATES = ["XNAS.ITCH", "EQUS.MINI"]


def day_request(dataset: str) -> sd.Request:
    base = sd.regular_requests(pilot.PILOT_SESSION.trade_date)[0]
    return sd.Request(dataset, sd.QUOTES, base.start, base.end, "regular")


def spreads(frame: pd.DataFrame) -> pd.DataFrame:
    """Per symbol: mean and median spread in basis points, median spread in cents."""
    session = pilot.PILOT_SESSION
    grid = measures.second_grid(session.regular_start - sd.LEAD_IN, session.regular_end)
    rows = []
    for sym, part in frame.groupby("sym", sort=False):
        g = measures.window_slice(measures.add_validity(measures.quotes_on_grid(part, grid)),
                                  session.regular_start, session.regular_end)
        cents = ((g["ask"] - g["bid"])[g["valid"]] * 100).median()
        rows.append({"symbol": sym, "mean_bps": g["spread_bps"].mean(), "median_bps": g["spread_bps"].median(),
                     "median_cents": cents, "coverage": g["valid"].mean()})
    return pd.DataFrame(rows).set_index("symbol")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--buy", action="store_true", help="download what is not cached yet")
    parser.add_argument("--all", action="store_true", help="use all 120 symbols instead of the pilot sample")
    parser.add_argument("--max-cost", type=float, default=2.0)
    args = parser.parse_args()

    import databento as db

    symbols = sd.load_symbols()
    if not args.all:
        symbols = pilot.sample(symbols)
    store = sd.Store(db.Historical(), symbols)
    requests = {name: day_request(name) for name in CANDIDATES}

    cost = sum(store.price(r) for r in requests.values())
    print(f"Cost of files not yet downloaded: ${cost:,.2f}")
    if cost > 0 and not args.buy:
        print("Nothing downloaded. Re-run with --buy.")
        return
    if cost > args.max_cost:
        sys.exit(f"Cost is above --max-cost (${args.max_cost:,.2f}). Stopping.")

    tables = {name: spreads(store.load(r)) for name, r in requests.items()}
    a, b = (tables[name].add_suffix(f"_{name.split('.')[0].lower()}") for name in CANDIDATES)
    both = a.join(b, how="outer")
    both["nasdaq_over_blend"] = both["mean_bps_xnas"] / both["mean_bps_equs"]
    pd.set_option("display.width", 220, "display.max_rows", 200)
    print("\nRegular-hours spread on September 23, 2026, by source:")
    print(both.round(3).sort_values("nasdaq_over_blend", ascending=False).to_string())
    print(f"\nMedian ratio of Nasdaq-only to blended spread: {both['nasdaq_over_blend'].median():.2f}")
    print(f"Symbols where Nasdaq-only is more than twice the blend: {(both['nasdaq_over_blend'] > 2).sum()} of {len(both)}")


if __name__ == "__main__":
    main()
