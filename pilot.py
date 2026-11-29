"""One-night pilot: prove the whole pipeline on real data for about a dollar.

Uses a single September 2026 session. September is the selection window, which
the pre-registration keeps out of every test, so this breaks no rule.

Usage
-----
    python pilot.py            # shows the price, downloads nothing
    python pilot.py --buy      # buys one night for a sample of symbols and runs every measure
    python pilot.py --buy --all   # same, for all 120 symbols
"""

from __future__ import annotations

import argparse
import sys
from datetime import date

import numpy as np
import pandas as pd

import build_panel
import study_data as sd
from study_calendar import Session

PILOT_SESSION = Session(evening=date(2026, 9, 22), trade_date=date(2026, 9, 23))

SHOW = ["symbol", "qs_on", "cov_on", "qs_8pm_boats", "qs_reg", "rel_spread", "eff_on", "eff_on_median",
        "trades_on", "r_on", "r_day", "r_24h", "rv_prev"]


def sample(symbols: pd.DataFrame) -> pd.DataFrame:
    """Every fifth stock and every fifth ETF: liquid and thin names alike."""
    stocks = symbols[symbols["group"] == "stock"].iloc[::5]
    etfs = symbols[symbols["group"] == "etf"].iloc[::5]
    return pd.concat([stocks, etfs], ignore_index=True)


def checks(panel: pd.DataFrame) -> list[tuple[str, bool, str]]:
    """Sanity checks on the pilot panel. Each is (name, passed, detail)."""
    n = len(panel)
    covered = panel["rel_spread"].notna().sum()
    out = [
        ("every symbol produced a row", n > 0 and panel["symbol"].is_unique, f"{n} rows"),
        ("most symbols pass the 25% coverage rule", covered >= 0.5 * n, f"{covered} of {n}"),
        ("overnight spreads are positive and under 500 bps at the median",
         bool(0 < panel["qs_on"].median() < 500), f"median {panel['qs_on'].median():.1f} bps"),
        ("regular-hours spreads are positive and tighter than overnight at the median",
         bool(0 < panel["qs_reg"].median() < panel["qs_on"].median()),
         f"median {panel['qs_reg'].median():.1f} bps"),
        ("regular-hours quotes cover most of the day",
         bool(panel["cov_reg"].median() > 0.9), f"median coverage {panel['cov_reg'].median():.2f}"),
        ("returns are computed and plausible",
         bool(panel["r_24h"].notna().mean() > 0.8 and panel["r_24h"].abs().max() < 0.5),
         f"{panel['r_24h'].notna().sum()} of {n} have a 24-hour return"),
        ("the three return legs add up to the 24-hour return where all exist", legs_add_up(panel), ""),
        ("overnight trades were matched to quotes", bool(panel["trades_on"].sum() > 0),
         f"{int(panel['trades_on'].sum()):,} trades"),
    ]
    return out


def legs_add_up(panel: pd.DataFrame) -> bool:
    """close(t-1) -> 9 p.m. -> 4 a.m. -> close(t) must chain to the 24-hour return."""
    d = panel.dropna(subset=["p_close_prev", "p_21", "p_04", "p_close"])
    if d.empty:
        return False
    chained = np.log(d["p_21"] / d["p_close_prev"]) + d["r_on"] + d["r_day"]
    return bool(np.allclose(chained, d["r_24h"], atol=1e-9))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--buy", action="store_true", help="download the pilot data")
    parser.add_argument("--all", action="store_true", help="use all 120 symbols instead of a sample")
    parser.add_argument("--max-cost", type=float, default=3.0, help="refuse to spend more than this")
    args = parser.parse_args()

    import databento as db

    symbols = sd.load_symbols()
    if not args.all:
        symbols = sample(symbols)
    store = sd.Store(db.Historical(), symbols)
    requests = sd.all_requests([PILOT_SESSION], "pre")

    cost, missing = build_panel.price_requests(store, requests)
    print(f"Pilot night: evening of {PILOT_SESSION.evening}, {len(symbols)} symbols, {len(requests)} files.")
    print(f"Cost of files not yet downloaded: ${cost:,.2f}")
    if missing and not args.buy:
        print("Nothing downloaded. Re-run with --buy to purchase and run the pilot.")
        return
    if cost > args.max_cost:
        sys.exit(f"Cost is above --max-cost (${args.max_cost:,.2f}). Stopping.")

    panel = build_panel.build("pilot", [PILOT_SESSION], store, "pre")
    sd.RESULTS_DIR.mkdir(exist_ok=True)
    panel.to_csv(sd.RESULTS_DIR / "pilot_panel.csv", index=False)

    pd.set_option("display.width", 220, "display.max_rows", 200)
    print("\nMeasures for the pilot night (spreads in basis points):")
    print(panel[SHOW].round(4).to_string(index=False))

    print("\nHow each boundary price was found (mid = quote midpoint, print = fallback, none = missing):")
    for column in ("src_close_prev", "src_21", "src_04", "src_close"):
        print(f"  {column:15s} {panel[column].value_counts().to_dict()}")

    print("\nChecks:")
    results = checks(panel)
    for name, passed, detail in results:
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}" + (f" ({detail})" if detail else ""))
    failed = [name for name, passed, _ in results if not passed]
    print("\nPILOT PASSED: the pipeline runs end to end on real data." if not failed
          else f"\nPILOT NEEDS A LOOK: {len(failed)} check(s) failed. Send this whole output.")


if __name__ == "__main__":
    main()
