"""Per stock-session measures, as defined in the pre-registration.

Pure functions only: no API calls and no file access, so every number here
can be checked by hand in the tests.

Quote records are Databento "BBO on interval" rows at one-second resolution.
A row is printed only when the quote or last trade changed during that second,
and its timestamp is the END of the second. So each row's quote stays in force
until the next row, and the code carries it forward onto a full one-second grid.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MAX_SPREAD_FRACTION = 0.05   # a snapshot wider than 5% of the midpoint is dropped
MIN_COVERAGE = 0.25          # a stock-night needs valid quotes for 25% of the session
MID_LOOKBACK_S = 300         # boundary price: last valid midpoint in the prior 5 minutes
TRADE_LOOKBACK_S = 1800      # fallback: last trade (or bar close) in the prior 30 minutes

NS_UTC = "datetime64[ns, UTC]"


def utc(ts) -> pd.Timestamp:
    ts = pd.Timestamp(ts)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def second_grid(start, end) -> pd.DatetimeIndex:
    """One timestamp per second for the interval (start, end], each marking a second's end."""
    return pd.date_range(utc(start) + pd.Timedelta(seconds=1), utc(end), freq="1s").astype(NS_UTC)


def quotes_on_grid(quotes: pd.DataFrame, grid: pd.DatetimeIndex) -> pd.DataFrame:
    """Carry one venue's quote rows for one symbol forward onto the grid.

    quotes needs columns ts (second-end timestamp), bid_px_00, ask_px_00. Rows
    before the grid starts are used to set the opening state.
    """
    out = pd.DataFrame({"bid": np.nan, "ask": np.nan}, index=grid)
    if quotes is None or quotes.empty:
        return out
    q = pd.DataFrame({
        "ts": pd.DatetimeIndex(quotes["ts"]).astype(NS_UTC),
        "bid": quotes["bid_px_00"].to_numpy(dtype=float),
        "ask": quotes["ask_px_00"].to_numpy(dtype=float),
    }).sort_values("ts", kind="stable")
    merged = pd.merge_asof(pd.DataFrame({"t": grid}), q, left_on="t", right_on="ts", direction="backward")
    out["bid"] = merged["bid"].to_numpy()
    out["ask"] = merged["ask"].to_numpy()
    return out


def best_of(grids: list[pd.DataFrame]) -> pd.DataFrame:
    """Best displayed quote across venues: highest bid and lowest ask each second."""
    if len(grids) == 1:
        return grids[0].copy()
    bids = np.column_stack([g["bid"].to_numpy() for g in grids])
    asks = np.column_stack([g["ask"].to_numpy() for g in grids])
    bids = np.where(bids > 0, bids, np.nan)
    asks = np.where(asks > 0, asks, np.nan)
    with np.errstate(all="ignore"):
        bid = np.where(np.isnan(bids).all(axis=1), np.nan, np.nanmax(np.nan_to_num(bids, nan=-np.inf), axis=1))
        ask = np.where(np.isnan(asks).all(axis=1), np.nan, np.nanmin(np.nan_to_num(asks, nan=np.inf), axis=1))
    return pd.DataFrame({"bid": bid, "ask": ask}, index=grids[0].index)


def add_validity(grid: pd.DataFrame) -> pd.DataFrame:
    """Add mid, spread_bps and valid columns using the pre-registered cleaning rule."""
    g = grid.copy()
    bid, ask = g["bid"].to_numpy(dtype=float), g["ask"].to_numpy(dtype=float)
    with np.errstate(all="ignore"):
        mid = (bid + ask) / 2.0
        frac = (ask - bid) / mid
        valid = (bid > 0) & (ask > bid) & (frac <= MAX_SPREAD_FRACTION)
    valid = np.nan_to_num(valid, nan=False).astype(bool)
    g["mid"] = np.where(valid, mid, np.nan)
    g["spread_bps"] = np.where(valid, frac * 1e4, np.nan)
    g["valid"] = valid
    return g


def window_slice(g: pd.DataFrame, start, end) -> pd.DataFrame:
    """Rows for seconds ending in (start, end]."""
    return g.loc[(g.index > utc(start)) & (g.index <= utc(end))]


def spread_stats(g: pd.DataFrame, start, end) -> tuple[float, float]:
    """(time-weighted quoted spread in bps, share of seconds with a valid quote)."""
    part = window_slice(g, start, end)
    if part.empty:
        return np.nan, 0.0
    coverage = float(part["valid"].mean())
    spread = float(part["spread_bps"].mean()) if part["valid"].any() else np.nan
    return spread, coverage


def mid_at(g: pd.DataFrame, t, lookback_s: int = MID_LOOKBACK_S) -> float:
    """Last valid midpoint in the lookback window ending at t."""
    part = window_slice(g, utc(t) - pd.Timedelta(seconds=lookback_s), t)
    mids = part["mid"].dropna()
    return float(mids.iloc[-1]) if len(mids) else np.nan


def last_price_before(prints: pd.DataFrame, t, price_col: str, lookback_s: int = TRADE_LOOKBACK_S) -> float:
    """Fallback boundary price: last trade or bar close in the lookback window ending at t."""
    if prints is None or prints.empty:
        return np.nan
    ts = pd.DatetimeIndex(prints["ts"]).astype(NS_UTC)
    keep = (ts > utc(t) - pd.Timedelta(seconds=lookback_s)) & (ts <= utc(t))
    part = prints.loc[keep]
    if part.empty:
        return np.nan
    return float(part.sort_values("ts", kind="stable")[price_col].iloc[-1])


def boundary_price(g: pd.DataFrame, t, prints: pd.DataFrame | None, price_col: str) -> tuple[float, str]:
    """Boundary price and which rule produced it: 'mid', 'print' or 'none'."""
    mid = mid_at(g, t)
    if np.isfinite(mid):
        return mid, "mid"
    fallback = last_price_before(prints, t, price_col)
    if np.isfinite(fallback):
        return fallback, "print"
    return np.nan, "none"


def effective_spread(trades: pd.DataFrame, g: pd.DataFrame, start, end) -> tuple[float, int, float, float]:
    """(volume-weighted effective spread in bps, trades used, share volume, median per-trade spread).

    Each trade is compared with the midpoint standing at the end of the last
    full second before it. The volume-weighted figure can be dominated by one
    large sweep on a quiet night, so the per-trade median is reported beside it.
    """
    if trades is None or trades.empty:
        return np.nan, 0, 0.0, np.nan
    t = trades.copy()
    t["ts"] = pd.DatetimeIndex(t["ts"]).astype(NS_UTC)
    t = t[(t["ts"] > utc(start)) & (t["ts"] <= utc(end))].sort_values("ts", kind="stable")
    volume = float(t["size"].sum())
    if t.empty:
        return np.nan, 0, 0.0, np.nan
    mids = pd.DataFrame({"t": g.index, "mid": g["mid"].to_numpy()})
    joined = pd.merge_asof(t, mids, left_on="ts", right_on="t", direction="backward", allow_exact_matches=False)
    joined = joined.dropna(subset=["mid"])
    joined = joined[joined["size"] > 0]
    if joined.empty:
        return np.nan, 0, volume, np.nan
    eff = 2.0 * (joined["price"] - joined["mid"]).abs() / joined["mid"] * 1e4
    weighted = float((eff * joined["size"]).sum() / joined["size"].sum())
    return weighted, int(len(joined)), volume, float(eff.median())


def realized_volatility(bars: pd.DataFrame) -> float:
    """Square root of the sum of squared one-minute log returns in a session."""
    if bars is None or len(bars) < 3:
        return np.nan
    closes = bars.sort_values("ts", kind="stable")["close"].to_numpy(dtype=float)
    closes = closes[closes > 0]
    if len(closes) < 3:
        return np.nan
    return float(np.sqrt(np.sum(np.diff(np.log(closes)) ** 2)))


def log_return(p_start: float, p_end: float) -> float:
    if not (np.isfinite(p_start) and np.isfinite(p_end)) or p_start <= 0 or p_end <= 0:
        return np.nan
    return float(np.log(p_end / p_start))


def relative_spread(qs_overnight: float, coverage: float, qs_regular: float) -> float:
    """H1 outcome: log of overnight spread over regular-hours spread."""
    if coverage < MIN_COVERAGE or not (np.isfinite(qs_overnight) and np.isfinite(qs_regular)):
        return np.nan
    if qs_overnight <= 0 or qs_regular <= 0:
        return np.nan
    return float(np.log(qs_overnight / qs_regular))


def session_measures(
    session,
    overnight_quotes: dict[str, pd.DataFrame],
    overnight_trades: pd.DataFrame | None,
    regular_quotes: pd.DataFrame | None,
    regular_bars: pd.DataFrame | None,
    prev_regular_quotes: pd.DataFrame | None,
    prev_regular_bars: pd.DataFrame | None,
    prev_close_time,
    blue_ocean: str,
) -> dict:
    """All measures for one symbol and one session.

    overnight_quotes maps venue name to that venue's quote rows for the symbol.
    """
    night = second_grid(session.blue_ocean_start, session.overnight_end)
    per_venue = {venue: quotes_on_grid(q, night) for venue, q in overnight_quotes.items()}
    best = add_validity(best_of(list(per_venue.values())))
    boats = add_validity(per_venue[blue_ocean]) if blue_ocean in per_venue else None

    day = second_grid(session.regular_start - pd.Timedelta(minutes=5), session.regular_end)
    regular = add_validity(quotes_on_grid(regular_quotes, day))

    out: dict = {}
    out["qs_on"], out["cov_on"] = spread_stats(best, session.overnight_start, session.overnight_end)
    if boats is not None:
        out["qs_on_boats"], out["cov_on_boats"] = spread_stats(boats, session.overnight_start, session.overnight_end)
        out["qs_8pm_boats"], out["cov_8pm_boats"] = spread_stats(boats, session.blue_ocean_start, session.overnight_start)
    else:
        out.update(qs_on_boats=np.nan, cov_on_boats=0.0, qs_8pm_boats=np.nan, cov_8pm_boats=0.0)
    out["qs_reg"], out["cov_reg"] = spread_stats(regular, session.regular_start, session.regular_end)
    out["rel_spread"] = relative_spread(out["qs_on"], out["cov_on"], out["qs_reg"])
    out["rel_spread_boats"] = relative_spread(out["qs_on_boats"], out["cov_on_boats"], out["qs_reg"])
    out["rel_spread_8pm_boats"] = relative_spread(out["qs_8pm_boats"], out["cov_8pm_boats"], out["qs_reg"])

    out["eff_on"], out["trades_on"], out["volume_on"], out["eff_on_median"] = effective_spread(
        overnight_trades, best, session.overnight_start, session.overnight_end
    )
    _, _, out["volume_8pm"], _ = effective_spread(
        overnight_trades, best, session.blue_ocean_start, session.overnight_start
    )
    out["volume_reg"] = float(regular_bars["volume"].sum()) if regular_bars is not None and len(regular_bars) else np.nan

    p21, s21 = boundary_price(best, session.overnight_start, overnight_trades, "price")
    p04, s04 = boundary_price(best, session.overnight_end, overnight_trades, "price")
    pclose, sclose = boundary_price(regular, session.regular_end, regular_bars, "close")
    if prev_regular_quotes is not None and prev_close_time is not None:
        prev_grid = second_grid(utc(prev_close_time) - pd.Timedelta(minutes=10), prev_close_time)
        prev = add_validity(quotes_on_grid(prev_regular_quotes, prev_grid))
        pprev, sprev = boundary_price(prev, prev_close_time, prev_regular_bars, "close")
    else:
        pprev, sprev = np.nan, "none"

    out.update(p_close_prev=pprev, p_21=p21, p_04=p04, p_close=pclose,
               src_close_prev=sprev, src_21=s21, src_04=s04, src_close=sclose)
    out["r_24h"] = log_return(pprev, pclose)
    out["r_on"] = log_return(p21, p04)
    out["r_day"] = log_return(p04, pclose)
    out["rv_prev"] = realized_volatility(prev_regular_bars)
    return out
