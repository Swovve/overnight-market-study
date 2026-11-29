"""Turn raw data into the stock-night panel the tests run on.

One row per symbol per session, with every measure in the pre-registration.

Usage
-----
    python build_panel.py --window pre      # after registration
    python build_panel.py --window post     # after the post-launch window closes
    python build_panel.py --window confirm  # only after the primary results are written

Add --buy to download whatever is not cached yet. Without it the script only
prints what the missing data would cost.
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

import measures
import study_data as sd
from study_calendar import LAUNCH_EVENING, REGULAR_CLOSE, Session, sessions


def price_requests(store: sd.Store, requests: list[sd.Request]) -> tuple[float, int]:
    total, missing = 0.0, 0
    for request in requests:
        if not store.is_cached(request):
            missing += 1
            total += store.price(request)
    return total, missing


def by_symbol(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    if frame is None or frame.empty:
        return {}
    return {sym: part for sym, part in frame.groupby("sym", sort=False)}


def build(window: str, session_list: list[Session], store: sd.Store, phase: str) -> pd.DataFrame:
    symbols = store.symbols
    regular_cache: dict = {}

    def regular(day):
        if day not in regular_cache:
            quotes_req, bars_req = sd.regular_requests(day)
            regular_cache[day] = (by_symbol(store.load(quotes_req)), by_symbol(store.load(bars_req)))
        return regular_cache[day]

    rows = []
    for n, session in enumerate(session_list, 1):
        print(f"  session {n}/{len(session_list)}: evening of {session.evening}")
        quotes_by_venue, trade_frames = {}, []
        for request in sd.overnight_requests(session, phase):
            frame = store.load(request)
            if request.schema == sd.QUOTES:
                quotes_by_venue[request.dataset] = by_symbol(frame)
            elif not frame.empty:
                trade_frames.append(frame[["ts", "sym", "price", "size"]])
        trades = by_symbol(pd.concat(trade_frames, ignore_index=True)) if trade_frames else {}

        prev_day = sd.previous_trading_day(session.trade_date)
        day_quotes, day_bars = regular(session.trade_date)
        prev_quotes, prev_bars = regular(prev_day)
        prev_close = sd.at(prev_day, REGULAR_CLOSE)

        for row in symbols.itertuples():
            sym = row.dot_symbol
            result = measures.session_measures(
                session,
                overnight_quotes={venue: frames.get(sym) for venue, frames in quotes_by_venue.items()},
                overnight_trades=trades.get(sym),
                regular_quotes=day_quotes.get(sym),
                regular_bars=day_bars.get(sym),
                prev_regular_quotes=prev_quotes.get(sym),
                prev_regular_bars=prev_bars.get(sym),
                prev_close_time=prev_close,
                blue_ocean=sd.BLUE_OCEAN,
            )
            rows.append({
                "window": window, "group": row.group, "rank": row.rank, "symbol": sym,
                "evening": session.evening.isoformat(), "trade_date": session.trade_date.isoformat(),
                "post": int(session.evening >= LAUNCH_EVENING), **result,
            })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--window", required=True, choices=["pre", "settle", "post", "confirm"])
    parser.add_argument("--buy", action="store_true", help="download data that is not cached yet")
    parser.add_argument("--max-cost", type=float, default=60.0, help="refuse to spend more than this in one run")
    args = parser.parse_args()

    sd.require_registration(args.window)

    import databento as db

    store = sd.Store(db.Historical(), sd.load_symbols())
    phase = sd.PHASE_OF_WINDOW[args.window]
    session_list = sessions(args.window)
    requests = sd.all_requests(session_list, phase)

    cost, missing = price_requests(store, requests)
    print(f"Window '{args.window}': {len(session_list)} sessions, {len(requests)} files, {missing} not yet downloaded.")
    print(f"Cost of the missing files: ${cost:,.2f}")
    if missing and not args.buy:
        print("Nothing downloaded. Re-run with --buy to purchase and build the panel.")
        return
    if cost > args.max_cost:
        sys.exit(f"Cost is above --max-cost (${args.max_cost:,.2f}). Stopping.")

    panel = build(args.window, session_list, store, phase)
    sd.RESULTS_DIR.mkdir(exist_ok=True)
    out = sd.RESULTS_DIR / f"panel_{args.window}.csv"
    panel.to_csv(out, index=False)
    print(f"Wrote {len(panel):,} stock-nights to {out}")


if __name__ == "__main__":
    main()
