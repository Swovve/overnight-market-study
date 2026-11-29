"""Freeze the study's symbol lists from September 2026 Blue Ocean volume.

Pre-registered rule
-------------------
Primary sample: the 100 U.S.-listed common stocks with the highest Blue Ocean
dollar volume in sessions starting September 1 to September 30, 2026, with a
price of at least $5 at the 4:00 p.m. close on September 30. ADRs and ETFs are
excluded. Secondary sample: the 20 highest-volume ETFs, chosen the same way.

This script only touches the selection window. It never reads pre-launch or
post-launch data.

Usage
-----
    python select_symbols.py              # dry run: shows the cost, downloads nothing
    python select_symbols.py --download   # downloads (if under --max-cost) and writes the lists

Re-running after a download uses the cached file and costs nothing, so
classification overrides can be added and the lists rebuilt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from study_calendar import BLUE_OCEAN_OPEN, ET, OVERNIGHT_CLOSE, WINDOWS, window_bounds

BLUE_OCEAN = "OCEA.MEMOIR"
PRICE_DATASET = "XNAS.ITCH"
N_STOCKS = 100
N_ETFS = 20
MIN_PRICE = 5.0
PRICE_DATE = WINDOWS["selection"][1]  # September 30, 2026

# Most exact first. Dollar volume is sum(close * volume) on bars, or
# sum(price * size) on trades.
SCHEMA_PREFERENCE = ["ohlcv-1m", "trades", "ohlcv-1h", "ohlcv-1d"]

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"          # not committed
REF_DIR = ROOT / "data" / "reference"    # not committed
OUT_DIR = ROOT / "selection"             # committed with the registration

SYMBOL_DIRECTORY = {
    "nasdaqlisted.txt": "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt",
    "otherlisted.txt": "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt",
}

ADR_RE = re.compile(r"depositary|\bADRs?\b|\bADSs?\b", re.I)
NOT_COMMON_RE = re.compile(
    r"warrant|\brights?\b|\bunits?\b|preferred|preference|\bnotes?\b|debenture|%|\bETN\b", re.I
)
COMMON_RE = re.compile(
    r"common stock|common shares|ordinary shares|capital stock|class [a-z]\b", re.I
)


# ----------------------------------------------------------------- pure logic

def classify(name: str | None, etf_flag: str | None) -> str:
    """Return 'etf', 'adr', 'common', 'other' or 'review'."""
    if etf_flag == "Y":
        return "etf"
    if not isinstance(name, str) or not name:
        return "review"
    if ADR_RE.search(name):
        return "adr"
    if NOT_COMMON_RE.search(name):
        return "other"
    if COMMON_RE.search(name):
        return "common"
    return "review"


def to_dot_symbol(symbol: str) -> str:
    """Blue Ocean writes class shares with a space ('BRK B'); Nasdaq uses a dot."""
    return symbol.strip().replace(" ", ".")


def in_blue_ocean_hours(ts) -> "pd.Index":
    """Boolean mask: timestamps between 8:00 p.m. and 4:00 a.m. Eastern."""
    hours = pd.DatetimeIndex(ts).tz_convert(ET).hour
    return (hours >= BLUE_OCEAN_OPEN.hour) | (hours < OVERNIGHT_CLOSE.hour)


def dollar_volume_by_symbol(df: pd.DataFrame, schema: str) -> pd.Series:
    """Blue Ocean dollar volume per symbol from bars or trades."""
    if df.empty:
        return pd.Series(dtype=float)
    ts = df["ts_event"] if "ts_event" in df.columns else df.index
    df = df.loc[in_blue_ocean_hours(ts)]
    if schema.startswith("ohlcv"):
        dollars = df["close"].astype(float) * df["volume"].astype(float)
    else:
        dollars = df["price"].astype(float) * df["size"].astype(float)
    return dollars.groupby(df["symbol"]).sum().sort_values(ascending=False)


def has_symbols(df: pd.DataFrame) -> bool:
    return "symbol" in df.columns and bool(df["symbol"].notna().any())


def fill_symbols(df: pd.DataFrame, symbology_json: dict) -> pd.DataFrame:
    """Attach symbol names using a symbology.resolve result.

    An all-symbols download carries instrument ids but no names, and Blue Ocean
    ids can change from one session to the next, so the lookup is by id and date.
    """
    from databento.common.symbology import InstrumentMap

    instrument_map = InstrumentMap()
    instrument_map.insert_json(symbology_json)
    ts = df["ts_event"] if "ts_event" in df.columns else df.index
    dates = pd.DatetimeIndex(ts).tz_convert("UTC").tz_localize(None).values.astype("datetime64[D]")
    ids = df["instrument_id"].to_numpy(dtype="uint64")
    out = df.copy()
    out["symbol"] = instrument_map.resolve_many(ids, dates)
    return out


def fill_symbols_from_definitions(df: pd.DataFrame, definitions: pd.DataFrame) -> pd.DataFrame:
    """Fallback: name each row from the latest definition record at or before it."""
    ts_name = "ts_event" if "ts_event" in df.columns else df.index.name or "index"
    left = df.drop(columns=["symbol"], errors="ignore").reset_index()
    left["_ts"] = pd.DatetimeIndex(left[ts_name]).tz_convert("UTC")
    left["_day"] = left["_ts"].dt.floor("D")
    right = definitions.reset_index()
    right_ts = "ts_recv" if "ts_recv" in right.columns else right.columns[0]
    right = pd.DataFrame({
        "_day": pd.DatetimeIndex(right[right_ts]).tz_convert("UTC").floor("D"),
        "instrument_id": right["instrument_id"].to_numpy(),
        "symbol": right["raw_symbol"].to_numpy(),
    }).drop_duplicates(["_day", "instrument_id"], keep="last")
    merged = left.merge(right, on=["_day", "instrument_id"], how="left")
    return merged.drop(columns=["_ts", "_day"]).set_index(ts_name)


def build_lists(
    ranked: pd.DataFrame, n_stocks: int = N_STOCKS, n_etfs: int = N_ETFS, min_price: float = MIN_PRICE
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """ranked needs: symbol, dollar_volume, security_class, price. Sorted or not."""
    ranked = ranked.sort_values("dollar_volume", ascending=False)
    priced = ranked[ranked["price"] >= min_price]
    stocks = priced[priced["security_class"] == "common"].head(n_stocks).copy()
    etfs = priced[priced["security_class"] == "etf"].head(n_etfs).copy()
    for frame in (stocks, etfs):
        frame.insert(0, "rank", range(1, len(frame) + 1))
    return stocks, etfs


def apply_overrides(ranked: pd.DataFrame, overrides: pd.DataFrame) -> pd.DataFrame:
    """overrides columns: symbol, security_class, reason."""
    ranked = ranked.copy()
    for row in overrides.itertuples():
        hit = ranked["symbol"] == row.symbol
        if hit.any():
            ranked.loc[hit, "security_class"] = row.security_class
            ranked.loc[hit, "class_source"] = f"override: {row.reason}"
    return ranked


# ------------------------------------------------------------------ data I/O

def download(url: str, path: Path) -> None:
    """Fetch a public reference file. Uses the certificate bundle that ships
    with the requests package, so it does not depend on the system's."""
    try:
        response = requests.get(url, timeout=60, headers={"User-Agent": "overnight-study/1.0"})
        response.raise_for_status()
    except requests.RequestException as error:
        sys.exit(
            f"Could not download {url}\n  {error}\n"
            f"Open that address in a browser, save the file as\n  {path}\n"
            "and run this command again."
        )
    path.write_bytes(response.content)


def load_symbol_directory() -> pd.DataFrame:
    """Nasdaq Trader symbol directory: name and ETF flag for every listed symbol."""
    REF_DIR.mkdir(parents=True, exist_ok=True)
    frames = []
    for filename, url in SYMBOL_DIRECTORY.items():
        path = REF_DIR / filename
        if not path.exists():
            print(f"Downloading {filename} ...")
            download(url, path)
        raw = pd.read_csv(path, sep="|", dtype=str)
        raw = raw[~raw.iloc[:, 0].str.startswith("File Creation Time", na=False)]
        if filename == "nasdaqlisted.txt":
            frames.append(pd.DataFrame({
                "dot_symbol": raw["Symbol"], "name": raw["Security Name"],
                "etf_flag": raw["ETF"], "test_issue": raw["Test Issue"],
            }))
        else:
            for column in ("NASDAQ Symbol", "ACT Symbol"):
                frames.append(pd.DataFrame({
                    "dot_symbol": raw[column], "name": raw["Security Name"],
                    "etf_flag": raw["ETF"], "test_issue": raw["Test Issue"],
                }))
    directory = pd.concat(frames, ignore_index=True).dropna(subset=["dot_symbol"])
    directory = directory[directory["test_issue"] != "Y"]
    return directory.drop_duplicates("dot_symbol").set_index("dot_symbol")


def pick_schema(client, dataset: str) -> str:
    available = client.metadata.list_schemas(dataset=dataset)
    for schema in SCHEMA_PREFERENCE:
        if schema in available:
            return schema
    sys.exit(f"{dataset} offers none of {SCHEMA_PREFERENCE}. Available: {available}")


def resolve_symbols(client, bars: pd.DataFrame, start, end, max_cost: float) -> pd.DataFrame:
    """Give every row its symbol name. Free via the symbology endpoint; falls
    back to a small definition download if that endpoint refuses the request."""
    utc_start = pd.Timestamp(start).tz_convert("UTC")
    utc_end = pd.Timestamp(end).tz_convert("UTC")
    mapping_path = RAW_DIR / "selection_symbology.json"
    try:
        if mapping_path.exists():
            mapping = json.loads(mapping_path.read_text())
        else:
            mapping = client.symbology.resolve(
                dataset=BLUE_OCEAN, symbols="ALL_SYMBOLS", stype_in="raw_symbol",
                stype_out="instrument_id", start_date=utc_start.date(),
                end_date=(utc_end + pd.Timedelta(days=1)).date(),
            )
            RAW_DIR.mkdir(parents=True, exist_ok=True)
            mapping_path.write_text(json.dumps(mapping))
        named = fill_symbols(bars, mapping)
        if has_symbols(named):
            return named
        print("Symbology lookup returned no names. Trying definition records ...")
    except Exception as error:  # noqa: BLE001 - report and fall back
        print(f"Symbology lookup failed ({type(error).__name__}: {error}). Trying definition records ...")

    cost = client.metadata.get_cost(
        dataset=BLUE_OCEAN, symbols="ALL_SYMBOLS", schema="definition", start=start, end=end
    )
    print(f"Definition records for the window: ${cost:,.2f}")
    if cost > max_cost:
        sys.exit("Definition download exceeds --max-cost. Stopping.")
    definitions = client.timeseries.get_range(
        dataset=BLUE_OCEAN, symbols="ALL_SYMBOLS", schema="definition", start=start, end=end
    ).to_df()
    return fill_symbols_from_definitions(bars, definitions)


def fetch_september_closes(client, dot_symbols: list[str], max_cost: float) -> pd.Series:
    """Last Nasdaq trade price before 4:00 p.m. ET on September 30, per symbol."""
    if not dot_symbols:
        return pd.Series(dtype=float)
    start = datetime.combine(PRICE_DATE, datetime.min.time(), tzinfo=ET).replace(hour=15)
    end = start.replace(hour=16)
    cost = client.metadata.get_cost(
        dataset=PRICE_DATASET, symbols=dot_symbols, schema="ohlcv-1h", start=start, end=end
    )
    print(f"Price check on {PRICE_DATASET}: ${cost:,.4f} for {len(dot_symbols)} symbols")
    if cost > max_cost:
        sys.exit("Price check exceeds --max-cost. Stopping.")
    bars = client.timeseries.get_range(
        dataset=PRICE_DATASET, symbols=dot_symbols, schema="ohlcv-1h", start=start, end=end
    ).to_df()
    if bars.empty:
        return pd.Series(dtype=float)
    return bars.groupby("symbol")["close"].last()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


REGISTERED_FILE = "registered_symbols.csv"
REGISTERED_COLUMNS = ["group", "rank", "symbol", "dot_symbol", "name", "security_class", "dollar_volume"]


def registered_table(stocks: pd.DataFrame, etfs: pd.DataFrame) -> pd.DataFrame:
    """The public form of the frozen lists: who is in the study, at what rank,
    and the September 2026 overnight dollar volume that set the rank.

    Dollar volume is computed from Blue Ocean ATS data and published as a
    one-time static list with the vendor's permission (Source: Databento, Blue
    Ocean ATS, OCEA.MEMOIR). Price, which comes from a different feed, is left out.
    """
    stocks, etfs = stocks.copy(), etfs.copy()
    stocks["group"], etfs["group"] = "stock", "etf"
    return pd.concat([stocks, etfs], ignore_index=True)[REGISTERED_COLUMNS]


def write_registered(out_dir: Path) -> Path:
    """Write registered_symbols.csv from the full lists and record its hash."""
    kind = {"symbol": str, "dot_symbol": str}
    table = registered_table(pd.read_csv(out_dir / "stocks_100.csv", dtype=kind),
                             pd.read_csv(out_dir / "etfs_20.csv", dtype=kind))
    path = out_dir / REGISTERED_FILE
    table.to_csv(path, index=False)
    meta_path = out_dir / "selection_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        meta.setdefault("sha256", {})[REGISTERED_FILE] = sha256(path)
        meta_path.write_text(json.dumps(meta, indent=2))
    return path


# ----------------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--download", action="store_true", help="download data and write the lists")
    parser.add_argument("--max-cost", type=float, default=20.0, help="refuse any single request above this many dollars")
    parser.add_argument("--registered-only", action="store_true",
                        help="rebuild registered_symbols.csv from the existing lists; no download")
    args = parser.parse_args()

    if args.registered_only:
        path = write_registered(OUT_DIR)
        print(f"Wrote {path} ({len(pd.read_csv(path))} symbols). Nothing was downloaded.")
        return

    import databento as db

    client = db.Historical()  # reads DATABENTO_API_KEY from the environment
    start, end = window_bounds("selection")
    schema = pick_schema(client, BLUE_OCEAN)
    cache = RAW_DIR / f"selection_{schema}.parquet"

    print(f"Selection window: {start} to {end}")
    print(f"Blue Ocean schema: {schema}")

    quoted = None
    if cache.exists():
        print(f"Using cached download: {cache}")
        bars = pd.read_parquet(cache)
    else:
        quoted = client.metadata.get_cost(
            dataset=BLUE_OCEAN, symbols="ALL_SYMBOLS", schema=schema, start=start, end=end
        )
        print(f"Cost to download all Blue Ocean symbols for the window: ${quoted:,.2f}")
        if not args.download:
            print("Dry run only. Re-run with --download to buy the data and build the lists.")
            return
        if quoted > args.max_cost:
            sys.exit(f"Cost is above --max-cost (${args.max_cost:,.2f}). Stopping.")
        bars = client.timeseries.get_range(
            dataset=BLUE_OCEAN, symbols="ALL_SYMBOLS", schema=schema, start=start, end=end
        ).to_df()
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        bars.to_parquet(cache)

    print(f"Rows downloaded: {len(bars):,}")
    if not has_symbols(bars):
        print("The download has instrument ids but no symbol names. Resolving them ...")
        bars = resolve_symbols(client, bars, start, end, args.max_cost)
        if not has_symbols(bars):
            sys.exit("Could not attach symbol names to the download. Send this output to get it fixed.")
        bars.to_parquet(cache)
    print(f"Rows with a symbol name: {int(bars['symbol'].notna().sum()):,}")

    volume = dollar_volume_by_symbol(bars, schema)
    print(f"Symbols with Blue Ocean volume in session hours: {len(volume):,}")
    if volume.empty:
        sys.exit("No volume found between 8:00 p.m. and 4:00 a.m. ET. Send this output to get it fixed.")
    ranked = volume.rename("dollar_volume").reset_index().rename(columns={"index": "symbol"})
    ranked["dot_symbol"] = ranked["symbol"].map(to_dot_symbol)

    directory = load_symbol_directory()
    ranked["name"] = ranked["dot_symbol"].map(directory["name"])
    ranked["etf_flag"] = ranked["dot_symbol"].map(directory["etf_flag"])
    ranked["security_class"] = [classify(n, e) for n, e in zip(ranked["name"], ranked["etf_flag"])]
    ranked["class_source"] = "rule"

    OUT_DIR.mkdir(exist_ok=True)
    overrides_path = OUT_DIR / "overrides.csv"
    if overrides_path.exists():
        overrides = pd.read_csv(overrides_path, dtype=str)
        ranked = apply_overrides(ranked, overrides)
        print(f"Applied {len(overrides)} classification overrides.")

    counts = ranked["security_class"].value_counts().to_dict()
    print(f"Classified: {counts}")
    matched = int(ranked["name"].notna().sum())
    print(f"Matched to the symbol directory: {matched:,} of {len(ranked):,}")
    if not counts.get("common") or not counts.get("etf"):
        print("Top symbols by volume, for diagnosis:")
        print(ranked.head(15)[["symbol", "dot_symbol", "name", "security_class"]].to_string(index=False))
        sys.exit("No common stocks or no ETFs were classified. Send this output to get it fixed.")

    # Price only the names that could make a list: generous margin over the cut.
    candidates = pd.concat([
        ranked[ranked["security_class"] == "common"].head(N_STOCKS * 2),
        ranked[ranked["security_class"] == "etf"].head(N_ETFS * 2),
    ])
    closes = fetch_september_closes(client, candidates["dot_symbol"].tolist(), args.max_cost)
    ranked["price"] = ranked["dot_symbol"].map(closes)

    stocks, etfs = build_lists(ranked)

    ranked.to_csv(OUT_DIR / "ranked_all.csv", index=False)
    stocks.to_csv(OUT_DIR / "stocks_100.csv", index=False)
    etfs.to_csv(OUT_DIR / "etfs_20.csv", index=False)

    meta = {
        "run_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "blue_ocean_dataset": BLUE_OCEAN,
        "blue_ocean_schema": schema,
        "window_start": start.isoformat(),
        "window_end": end.isoformat(),
        "price_dataset": PRICE_DATASET,
        "price_rule": f"last Nasdaq trade before 16:00 ET on {PRICE_DATE}, at least ${MIN_PRICE:g}",
        "cost_quoted_usd": quoted,
        "symbols_ranked": int(len(ranked)),
        "stocks_selected": int(len(stocks)),
        "etfs_selected": int(len(etfs)),
        "databento_version": db.__version__,
        "sha256": {name: sha256(OUT_DIR / name) for name in ("stocks_100.csv", "etfs_20.csv")},
    }
    (OUT_DIR / "selection_meta.json").write_text(json.dumps(meta, indent=2))
    write_registered(OUT_DIR)

    print(f"\nSelected {len(stocks)} stocks and {len(etfs)} ETFs. Files are in {OUT_DIR}/")
    review = ranked.head(300)
    review = review[review["security_class"] == "review"]
    if len(review):
        print("\nThese high-volume symbols could not be classified by rule. Add each to")
        print("selection/overrides.csv (columns: symbol,security_class,reason) and re-run:")
        print(review[["symbol", "name", "dollar_volume"]].to_string(index=False))
    if len(stocks) < N_STOCKS or len(etfs) < N_ETFS:
        print("\nWARNING: a list is short. Check ranked_all.csv before freezing.")


if __name__ == "__main__":
    main()
