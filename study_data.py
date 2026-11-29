"""Data access for the study: what to request, what it costs, and a local cache.

Nothing is downloaded twice. Every file lands in data/raw/, which git ignores.
"""

from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from study_calendar import ET, REGULAR_CLOSE, REGULAR_OPEN, Session, is_trading_day

BLUE_OCEAN = "OCEA.MEMOIR"
REGULAR = "XNAS.ITCH"          # daytime benchmark: Nasdaq's own best bid and ask
QUOTES = "bbo-1s"
TRADES = "trades"
BARS = "ohlcv-1m"
LEAD_IN = timedelta(minutes=5)  # quotes fetched before the open so the opening state is known

# Venues whose quotes make up the primary overnight spread: the best displayed
# quote across the venues in the data. Before launch only Blue Ocean trades
# overnight. After launch it is Blue Ocean plus Nasdaq's Night Session: the
# data vendor confirmed on November 29, 2026 that Nasdaq is the only exchange
# whose overnight session it sells as historical data at launch. The overnight
# sessions on NYSE Arca, Cboe EDGX, MEMX and 24X are therefore not included.
OVERNIGHT_VENUES = {
    "pre": [BLUE_OCEAN],
    "post": [BLUE_OCEAN, "XNAS.ITCH"],
}
PHASE_OF_WINDOW = {"pilot": "pre", "pre": "pre", "settle": "post", "post": "post", "confirm": "post"}
NEEDS_REGISTRATION = {"pre", "settle", "post", "confirm"}

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
LIST_DIR = ROOT / "selection"
RESULTS_DIR = ROOT / "results"
REGISTERED_FILE = ROOT / "REGISTERED.txt"


def require_registration(window: str) -> None:
    """Study-window data may only be touched after the plan is registered."""
    if window in NEEDS_REGISTRATION and not REGISTERED_FILE.exists():
        sys.exit(
            f"Refusing to touch '{window}' data: the plan is not registered yet.\n"
            "After registering on OSF, create REGISTERED.txt in this folder containing the\n"
            "registration link and the date, commit it, then run this again."
        )


def load_symbols() -> pd.DataFrame:
    """The frozen lists: one row per symbol with group ('stock' or 'etf') and rank.

    Reads the registered file, so the study runs on exactly what was published.
    """
    table = pd.read_csv(LIST_DIR / "registered_symbols.csv", dtype={"symbol": str, "dot_symbol": str})
    return table[["group", "rank", "symbol", "dot_symbol"]]


def previous_trading_day(d: date) -> date:
    d -= timedelta(days=1)
    while not is_trading_day(d):
        d -= timedelta(days=1)
    return d


def at(d: date, t) -> datetime:
    return datetime.combine(d, t, tzinfo=ET)


@dataclass(frozen=True)
class Request:
    dataset: str
    schema: str
    start: datetime
    end: datetime
    role: str  # 'overnight' or 'regular'

    def symbols_for(self, symbols: pd.DataFrame) -> list[str]:
        column = "symbol" if self.dataset == BLUE_OCEAN else "dot_symbol"
        return symbols[column].tolist()

    def path(self, symbols: pd.DataFrame) -> Path:
        names = ",".join(sorted(self.symbols_for(symbols)))
        tag = hashlib.sha256(names.encode()).hexdigest()[:8]
        stamp = f"{self.start:%Y%m%dT%H%M}_{self.end:%Y%m%dT%H%M}"
        return RAW_DIR / self.dataset / self.schema / f"{stamp}_{len(symbols)}_{tag}.parquet"


def overnight_requests(session: Session, phase: str) -> list[Request]:
    out = []
    for venue in OVERNIGHT_VENUES[phase]:
        # Blue Ocean opens at 8 p.m.; the exchange sessions open at 9 p.m.
        start = session.blue_ocean_start if venue == BLUE_OCEAN else session.overnight_start
        out.append(Request(venue, QUOTES, start, session.overnight_end, "overnight"))
        out.append(Request(venue, TRADES, start, session.overnight_end, "overnight"))
    return out


def regular_requests(day: date) -> list[Request]:
    close = at(day, REGULAR_CLOSE)
    open_ = at(day, REGULAR_OPEN)
    return [
        Request(REGULAR, QUOTES, open_ - LEAD_IN, close, "regular"),
        Request(REGULAR, BARS, open_, close, "regular"),
    ]


def regular_days(sessions: list[Session]) -> list[date]:
    """Every trade date plus the trading day before it (for the prior close)."""
    days = set()
    for s in sessions:
        days.add(s.trade_date)
        days.add(previous_trading_day(s.trade_date))
    return sorted(days)


def all_requests(sessions: list[Session], phase: str) -> list[Request]:
    out = []
    for s in sessions:
        out.extend(overnight_requests(s, phase))
    for day in regular_days(sessions):
        out.extend(regular_requests(day))
    return out


class Store:
    """Prices and fetches requests through the Databento client, with a file cache."""

    def __init__(self, client, symbols: pd.DataFrame):
        self.client = client
        self.symbols = symbols

    def is_cached(self, request: Request) -> bool:
        return request.path(self.symbols).exists()

    def price(self, request: Request) -> float:
        if self.is_cached(request):
            return 0.0
        return float(self.client.metadata.get_cost(
            dataset=request.dataset, symbols=request.symbols_for(self.symbols),
            schema=request.schema, start=request.start, end=request.end,
        ))

    def fetch(self, request: Request) -> pd.DataFrame:
        path = request.path(self.symbols)
        if path.exists():
            return pd.read_parquet(path)
        frame = self.client.timeseries.get_range(
            dataset=request.dataset, symbols=request.symbols_for(self.symbols),
            schema=request.schema, start=request.start, end=request.end,
        ).to_df()
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path)
        return frame

    def load(self, request: Request) -> pd.DataFrame:
        """Fetch and tidy: a 'ts' column, a dot-style 'sym' column, plain index."""
        return tidy(self.fetch(request), request)


def tidy(frame: pd.DataFrame, request: Request) -> pd.DataFrame:
    """Normalise a raw download.

    ts is the timestamp each measure needs: the second-end for quotes, the
    exchange event time for trades, the bar start for bars.
    """
    if frame is None or frame.empty:
        return pd.DataFrame(columns=["ts", "sym"])
    out = frame.reset_index()
    if request.schema == QUOTES:
        out["ts"] = out["ts_recv"]
    else:
        out["ts"] = out["ts_event"]
    out["sym"] = out["symbol"].astype(str).str.strip().str.replace(" ", ".", regex=False)
    return out
