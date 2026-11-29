"""Price the study's data before buying any of it.

Run this after select_symbols.py has written the symbol lists. It calls only
Databento's cost endpoint, which is free, and downloads no market data.

It prices one-second top-of-book quotes plus trades for:
  * Blue Ocean, 8:00 p.m. to 4:00 a.m. ET (includes the untreated 8 to 9 p.m. hour)
  * regular hours, 9:30 a.m. to 4:00 p.m. ET, from each candidate source

for three groups (stocks ranked 1-50, stocks ranked 51-100, the 20 ETFs), so the
50-stock and 100-stock designs can be compared.

By default it prices a sample of sessions and scales up. Use --exact to price
every session (slower, more API calls).

Usage
-----
    python quote_cost.py
    python quote_cost.py --exact
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from study_calendar import sessions

BLUE_OCEAN = "OCEA.MEMOIR"
# Regular-hours sources to price, best first. The registration must name one.
REGULAR_CANDIDATES = ["EQUS.SIP", "EQUS.MINI", "XNAS.ITCH"]
QUOTE_SCHEMAS = ["bbo-1s", "mbp-1"]   # first one the dataset offers is used
TRADE_SCHEMA = "trades"
FREE_CREDIT = 125.0

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "selection"


def spread_sample(items: list, n: int) -> list:
    """n items spread evenly across the list (all of them if n >= len)."""
    if n >= len(items):
        return list(items)
    step = (len(items) - 1) / (n - 1)
    return [items[round(i * step)] for i in range(n)]


def scale_up(sample_costs: list[float], total_sessions: int) -> float:
    """Mean cost per sampled session times the number of sessions."""
    if not sample_costs:
        return float("nan")
    return sum(sample_costs) / len(sample_costs) * total_sessions


def load_groups() -> dict[str, pd.DataFrame]:
    stocks = pd.read_csv(OUT_DIR / "stocks_100.csv", dtype={"symbol": str, "dot_symbol": str})
    etfs = pd.read_csv(OUT_DIR / "etfs_20.csv", dtype={"symbol": str, "dot_symbol": str})
    return {
        "stocks 1-50": stocks[stocks["rank"] <= 50],
        "stocks 51-100": stocks[stocks["rank"] > 50],
        "ETFs": etfs,
    }


def available_end(client, dataset: str) -> pd.Timestamp:
    rng = client.metadata.get_dataset_range(dataset=dataset)
    end = pd.Timestamp(rng["end"])
    return end.tz_localize("UTC") if end.tzinfo is None else end.tz_convert("UTC")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--exact", action="store_true", help="price every session instead of a sample")
    parser.add_argument("--sample", type=int, default=6, help="sessions to sample when not --exact")
    args = parser.parse_args()

    import databento as db

    client = db.Historical()  # reads DATABENTO_API_KEY from the environment
    groups = load_groups()
    all_datasets = set(client.metadata.list_datasets())

    sources = {}  # label -> (dataset, symbol column, which session window)
    if BLUE_OCEAN in all_datasets:
        sources["Blue Ocean overnight"] = (BLUE_OCEAN, "symbol", "overnight")
    for dataset in REGULAR_CANDIDATES:
        if dataset in all_datasets:
            sources[f"Regular hours ({dataset})"] = (dataset, "dot_symbol", "regular")
        else:
            print(f"Skipping {dataset}: not available on this account.")

    pre = sessions("pre")
    n_post = len(sessions("post"))
    n_confirm = len(sessions("confirm"))
    rows = []

    for label, (dataset, symbol_col, kind) in sources.items():
        schemas = client.metadata.list_schemas(dataset=dataset)
        quote_schema = next((s for s in QUOTE_SCHEMAS if s in schemas), None)
        if quote_schema is None or TRADE_SCHEMA not in schemas:
            print(f"Skipping {label}: needs one of {QUOTE_SCHEMAS} plus trades. Offers {schemas}.")
            continue
        if quote_schema != "bbo-1s":
            print(f"NOTE: {dataset} has no one-second quotes; pricing {quote_schema} instead (larger).")

        last = available_end(client, dataset)
        usable = [s for s in pre if (s.overnight_end if kind == "overnight" else s.regular_end) <= last]
        if not usable:
            print(f"Skipping {label}: no pre-launch sessions are available yet.")
            continue
        chosen = usable if args.exact else spread_sample(usable, args.sample)
        print(f"{label}: pricing {len(chosen)} of {len(pre)} pre-launch sessions ...")

        for group_name, frame in groups.items():
            symbols = frame[symbol_col].tolist()
            for schema in (quote_schema, TRADE_SCHEMA):
                costs = []
                for s in chosen:
                    start, end = (
                        (s.blue_ocean_start, s.overnight_end) if kind == "overnight"
                        else (s.regular_start, s.regular_end)
                    )
                    costs.append(client.metadata.get_cost(
                        dataset=dataset, symbols=symbols, schema=schema, start=start, end=end
                    ))
                    time.sleep(0.1)
                rows.append({
                    "source": label, "dataset": dataset, "schema": schema, "group": group_name,
                    "sessions_priced": len(chosen),
                    "pre_usd": scale_up(costs, len(pre)),
                    "post_usd_est": scale_up(costs, n_post),
                    "confirm_usd_est": scale_up(costs, n_confirm),
                })

    if not rows:
        print("Nothing could be priced.")
        return

    table = pd.DataFrame(rows)
    table["all_windows_usd_est"] = table[["pre_usd", "post_usd_est", "confirm_usd_est"]].sum(axis=1)
    pd.set_option("display.width", 200)
    print("\nCost by source, schema and group (US dollars):")
    print(table.round(2).to_string(index=False))

    by = table.groupby(["source", "group"])["all_windows_usd_est"].sum().unstack("group")
    print("\nTotals by design, pre + post + confirmation windows:")
    summary = {}
    overnight = by.loc["Blue Ocean overnight"] if "Blue Ocean overnight" in by.index else None
    for source in by.index:
        if source == "Blue Ocean overnight" or overnight is None:
            continue
        both = by.loc[source] + overnight
        fifty = both["stocks 1-50"] + both["ETFs"]
        hundred = fifty + both["stocks 51-100"]
        summary[source] = {"50 stocks + ETFs": round(fifty, 2), "100 stocks + ETFs": round(hundred, 2)}
        print(f"  Blue Ocean + {source}:  50 stocks ${fifty:,.2f}   100 stocks ${hundred:,.2f}")

    print(f"\nFree signup credit: ${FREE_CREDIT:,.2f}")
    print("Post-launch and confirmation figures are estimates: that data does not exist yet.")
    print("After launch, quotes from the exchange overnight sessions add to the overnight cost.")

    (OUT_DIR / "cost_quote.json").write_text(json.dumps({
        "run_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "exact": args.exact,
        "rows": table.round(4).to_dict(orient="records"),
        "totals_by_design": summary,
    }, indent=2))
    print(f"\nSaved to {OUT_DIR / 'cost_quote.json'}")


if __name__ == "__main__":
    main()
