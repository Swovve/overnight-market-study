"""Build selection/earnings_dates.csv: the stock-nights dropped by the
"earnings nights excluded" check.

Source: SEC EDGAR. A company's earnings release reaches the SEC as a Form 8-K
that lists Item 2.02 (Results of Operations and Financial Condition). EDGAR
records the moment it accepted each filing.

Rule, fixed in the registered plan: a release belongs to the first trading day
whose 4:00 p.m. ET close is at or after the acceptance time. A release at
4:30 p.m. Monday therefore marks Tuesday's trade date, whose overnight session
starts Monday evening. A release at 7:00 a.m. Tuesday also marks Tuesday.

Companies that report on Form 6-K file no 8-K. The script lists every stock
with no match so its dates can be added by hand in
selection/earnings_manual.csv (columns: symbol, released_et, link), where
released_et is the Eastern time of the company's own press release, written
like 2026-11-04 16:05.

This script reads public filing dates only. It downloads no market data.

    python earnings_dates.py --email you@example.com
"""
from __future__ import annotations

import argparse
import os
import sys
import time as clock
from datetime import date, datetime, time, timedelta, timezone

import pandas as pd

import study_data as sd
from study_calendar import ET, REGULAR_CLOSE, WINDOWS, is_trading_day

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
OLDER_URL = "https://data.sec.gov/submissions/{name}"
EARNINGS_ITEM = "2.02"
PAUSE_SECONDS = 0.2  # the SEC asks for at most 10 requests a second

OUT_FILE = sd.LIST_DIR / "earnings_dates.csv"
MANUAL_FILE = sd.LIST_DIR / "earnings_manual.csv"
COLUMNS = ["symbol", "trade_date", "accepted_et", "source", "reference", "note"]

# EDGAR accepts filings from 6:00 a.m. to 10:00 p.m. Eastern. A time outside
# that range means the timestamp was misread and is flagged in the output.
EDGAR_OPENS, EDGAR_CLOSES = time(6, 0), time(22, 0)


def valid_email(text: str | None) -> bool:
    """A plain shape check, enough to catch a blank or a placeholder left in."""
    if not text or " " in text or text.count("@") != 1:
        return False
    name, domain = text.split("@")
    return bool(name) and "." in domain and not domain.startswith(".") and not domain.endswith(".")


def trade_date_for(moment: datetime) -> date:
    """First trading day whose 4:00 p.m. ET close is at or after `moment`."""
    local = moment.astimezone(ET)
    day = local.date()
    if is_trading_day(day) and local.time() <= REGULAR_CLOSE:
        return day
    day += timedelta(days=1)
    while not is_trading_day(day):
        day += timedelta(days=1)
    return day


def parse_accepted(stamp: str) -> datetime:
    """EDGAR's acceptanceDateTime is UTC, written like 2026-11-02T21:30:23.000Z."""
    return datetime.strptime(stamp[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)


def sec_ticker(dot_symbol: str) -> str:
    """The SEC writes share classes with a dash: BRK.B is BRK-B."""
    return dot_symbol.replace(".", "-").upper()


def get_json(url: str, email: str) -> dict:
    import requests

    response = requests.get(url, headers={"User-Agent": f"overnight-market-study {email}"}, timeout=60)
    if response.status_code == 403:
        sys.exit(f"The SEC refused the request (403) for {url}\n"
                 "It does this when the contact email is missing or not a real address, or when\n"
                 "requests arrive too fast. Check the email after --email and try again in a few minutes.")
    response.raise_for_status()
    clock.sleep(PAUSE_SECONDS)
    return response.json()


def ticker_to_cik(email: str, fetch=get_json) -> dict[str, int]:
    table = fetch(TICKERS_URL, email)
    rows = table.values() if isinstance(table, dict) else table
    return {str(row["ticker"]).upper(): int(row["cik_str"]) for row in rows}


def filing_table(block: dict) -> pd.DataFrame:
    keep = ["accessionNumber", "filingDate", "acceptanceDateTime", "form", "items"]
    return pd.DataFrame({key: block.get(key, []) for key in keep})


def company_filings(cik: int, start: date, email: str, fetch=get_json) -> pd.DataFrame:
    """Every filing from `start` on. The first page holds the newest filings;
    older pages are read only when the first does not reach back far enough."""
    page = fetch(SUBMISSIONS_URL.format(cik=cik), email)
    filings = page.get("filings", {})
    tables = [filing_table(filings.get("recent", {}))]
    for older in filings.get("files", []):
        ends = older.get("filingTo")
        if ends is None or date.fromisoformat(ends) >= start:
            older_page = fetch(OLDER_URL.format(name=older["name"]), email)
            # Older pages hold the same lists at the top level.
            tables.append(filing_table(older_page.get("filings", {}).get("recent", older_page)))
    return pd.concat(tables, ignore_index=True)


def earnings_rows(symbol: str, filings: pd.DataFrame, start: date, end: date) -> list[dict]:
    rows = []
    for filing in filings.itertuples():
        if filing.form != "8-K" or EARNINGS_ITEM not in str(filing.items).split(","):
            continue
        accepted = parse_accepted(filing.acceptanceDateTime).astimezone(ET)
        trade_date = trade_date_for(accepted)
        if not start <= trade_date <= end:
            continue
        in_hours = EDGAR_OPENS <= accepted.time() <= EDGAR_CLOSES
        rows.append({
            "symbol": symbol, "trade_date": trade_date.isoformat(),
            "accepted_et": accepted.strftime("%Y-%m-%d %H:%M:%S"), "source": "8-K item 2.02",
            "reference": filing.accessionNumber, "note": "" if in_hours else "outside EDGAR hours, check",
        })
    return rows


def manual_rows(start: date, end: date) -> list[dict]:
    if not MANUAL_FILE.exists():
        return []
    rows = []
    for entry in pd.read_csv(MANUAL_FILE, dtype=str).itertuples():
        released = datetime.strptime(entry.released_et.strip(), "%Y-%m-%d %H:%M").replace(tzinfo=ET)
        trade_date = trade_date_for(released)
        if start <= trade_date <= end:
            rows.append({
                "symbol": entry.symbol.strip(), "trade_date": trade_date.isoformat(),
                "accepted_et": released.strftime("%Y-%m-%d %H:%M:%S"), "source": "company press release",
                "reference": entry.link.strip(), "note": "entered by hand",
            })
    return rows


def build(symbols: list[str], start: date, end: date, email: str, fetch=get_json) -> tuple[pd.DataFrame, list[str]]:
    """Returns the earnings table and the symbols that still need a hand entry."""
    ciks = ticker_to_cik(email, fetch)
    rows = manual_rows(start, end)
    for symbol in symbols:
        cik = ciks.get(sec_ticker(symbol))
        if cik is not None:
            rows += earnings_rows(symbol, company_filings(cik, start, email, fetch), start, end)
    table = pd.DataFrame(rows, columns=COLUMNS).drop_duplicates(["symbol", "trade_date"])
    table = table.sort_values(["symbol", "trade_date"]).reset_index(drop=True)
    found = set(table["symbol"])
    missing = [s for s in symbols if s not in found]
    return table, missing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--email", default=os.environ.get("SEC_CONTACT_EMAIL"),
                        help="your email; the SEC requires a contact in every request")
    parser.add_argument("--start", type=date.fromisoformat, default=WINDOWS["pre"][0])
    parser.add_argument("--end", type=date.fromisoformat, default=min(date.today(), WINDOWS["confirm"][1]))
    args = parser.parse_args()
    if not valid_email(args.email):
        sys.exit("Add your real email after --email, like --email jane@gmail.com. "
                 "The SEC blocks requests that carry no contact address.")

    symbols = sd.load_symbols()
    stocks = symbols.loc[symbols["group"] == "stock", "dot_symbol"].tolist()
    print(f"Reading SEC filings for {len(stocks)} stocks, trade dates {args.start} to {args.end}.")
    table, missing = build(stocks, args.start, args.end, args.email)
    table.to_csv(OUT_FILE, index=False)

    flagged = int((table["note"] == "outside EDGAR hours, check").sum())
    print(f"Wrote {OUT_FILE}: {len(table)} earnings nights for {table['symbol'].nunique()} stocks.")
    if flagged:
        print(f"{flagged} rows have a time outside EDGAR's hours. Look at them before using the file.")
    if missing:
        print(f"\n{len(missing)} stocks have no earnings filing in this range: {', '.join(missing)}")
        print(f"If any of them reported, add the release time to {MANUAL_FILE.name} and run again.")


if __name__ == "__main__":
    main()
