"""Study windows and session calendar for the overnight trading launch study.

Everything here mirrors the pre-registration document. If a date changes there,
change it here in the same commit and log an amendment.

A "session" is one overnight trading session. It is identified by the evening it
starts on (Sunday to Thursday) and carries the trade date of the following
morning.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")

# Full-day market holidays (NYSE calendar, 2026 and 2027).
HOLIDAYS = {
    date(2026, 1, 1), date(2026, 1, 19), date(2026, 2, 16), date(2026, 4, 3),
    date(2026, 5, 25), date(2026, 6, 19), date(2026, 7, 3), date(2026, 9, 7),
    date(2026, 11, 26), date(2026, 12, 25),
    date(2027, 1, 1), date(2027, 1, 18), date(2027, 2, 15), date(2027, 3, 26),
    date(2027, 5, 31), date(2027, 6, 18), date(2027, 7, 5), date(2027, 9, 6),
    date(2027, 11, 25), date(2027, 12, 24),
}

# 1:00 p.m. early closes.
EARLY_CLOSES = {date(2026, 11, 27), date(2026, 12, 24), date(2027, 11, 26)}

# Window boundaries are the first and last EVENING a session starts on.
WINDOWS = {
    "selection": (date(2026, 9, 1), date(2026, 9, 30)),
    "pre": (date(2026, 10, 4), date(2026, 12, 3)),
    "settle": (date(2026, 12, 6), date(2027, 1, 1)),
    "post": (date(2027, 1, 3), date(2027, 2, 25)),
    "confirm": (date(2027, 2, 28), date(2027, 4, 22)),
}

LAUNCH_EVENING = date(2026, 12, 6)

# Clock times, Eastern.
BLUE_OCEAN_OPEN = time(20, 0)   # Blue Ocean session start
EXCHANGE_OPEN = time(21, 0)     # exchange overnight session start (treated hours)
OVERNIGHT_CLOSE = time(4, 0)    # both end at 4:00 a.m.
REGULAR_OPEN = time(9, 30)
REGULAR_CLOSE = time(16, 0)


def is_trading_day(d: date) -> bool:
    return d.weekday() < 5 and d not in HOLIDAYS


def _near_special_day(trade_date: date) -> bool:
    """True if the adjacent trading day is an early close, or a holiday sits
    between this trade date and the adjacent trading day (either direction)."""
    for step in (1, -1):
        d = trade_date + timedelta(days=step)
        while not is_trading_day(d):
            if d in HOLIDAYS:
                return True
            d += timedelta(days=step)
        if d in EARLY_CLOSES:
            return True
    return False


def is_excluded_trade_date(trade_date: date) -> bool:
    """Pre-registered exclusion: holiday, early close, or the trading day
    before or after one."""
    if trade_date in HOLIDAYS or trade_date in EARLY_CLOSES:
        return True
    return _near_special_day(trade_date)


@dataclass(frozen=True)
class Session:
    evening: date      # calendar date the session starts on
    trade_date: date   # the following morning

    def _at(self, d: date, t: time) -> datetime:
        return datetime.combine(d, t, tzinfo=ET)

    @property
    def blue_ocean_start(self) -> datetime:
        return self._at(self.evening, BLUE_OCEAN_OPEN)

    @property
    def overnight_start(self) -> datetime:
        return self._at(self.evening, EXCHANGE_OPEN)

    @property
    def overnight_end(self) -> datetime:
        return self._at(self.trade_date, OVERNIGHT_CLOSE)

    @property
    def regular_start(self) -> datetime:
        return self._at(self.trade_date, REGULAR_OPEN)

    @property
    def regular_end(self) -> datetime:
        return self._at(self.trade_date, REGULAR_CLOSE)


def sessions(window: str, apply_exclusions: bool = True) -> list[Session]:
    """All sessions in a window, Sunday to Thursday evenings.

    The selection window never applies exclusions: it only ranks volume.
    """
    first, last = WINDOWS[window]
    out = []
    d = first
    while d <= last:
        if d.weekday() in (6, 0, 1, 2, 3):  # Sunday=6, Monday..Thursday=0..3
            trade_date = d + timedelta(days=1)
            if is_trading_day(trade_date):
                if not (apply_exclusions and is_excluded_trade_date(trade_date)):
                    out.append(Session(d, trade_date))
        d += timedelta(days=1)
    return out


def window_bounds(window: str) -> tuple[datetime, datetime]:
    """Earliest Blue Ocean open and latest overnight close in a window."""
    first, last = WINDOWS[window]
    start = datetime.combine(first, BLUE_OCEAN_OPEN, tzinfo=ET)
    end = datetime.combine(last + timedelta(days=1), OVERNIGHT_CLOSE, tzinfo=ET)
    return start, end


if __name__ == "__main__":
    for name in WINDOWS:
        kept = sessions(name, apply_exclusions=name != "selection")
        every = sessions(name, apply_exclusions=False)
        print(f"{name:10s} {WINDOWS[name][0]} to {WINDOWS[name][1]}: "
              f"{len(kept)} sessions kept of {len(every)}")
