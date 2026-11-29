"""Offline tests: no API key and no network needed.

Run with:  python -m pytest -q
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import quote_cost
import select_symbols
import study_calendar as cal


# ------------------------------------------------------------------ calendar

def test_window_evenings_are_sunday_to_thursday():
    for name in cal.WINDOWS:
        for s in cal.sessions(name, apply_exclusions=False):
            assert s.evening.weekday() in (6, 0, 1, 2, 3)
            assert cal.is_trading_day(s.trade_date)


def test_thanksgiving_week_exclusions():
    kept = {s.trade_date for s in cal.sessions("pre")}
    for d in (date(2026, 11, 25), date(2026, 11, 26), date(2026, 11, 27), date(2026, 11, 30)):
        assert d not in kept
    assert date(2026, 11, 24) in kept
    assert date(2026, 12, 1) in kept


def test_post_window_exclusions():
    kept = {s.trade_date for s in cal.sessions("post")}
    dropped = {
        date(2027, 1, 4),                                        # after New Year's Day
        date(2027, 1, 15), date(2027, 1, 18), date(2027, 1, 19),  # around MLK Day
        date(2027, 2, 12), date(2027, 2, 15), date(2027, 2, 16),  # around Washington's Birthday
    }
    assert not (kept & dropped)
    assert len(cal.sessions("post", apply_exclusions=False)) - len(kept) == 5  # the two holidays hold no session at all


def test_session_counts():
    assert len(cal.sessions("pre")) == 41
    assert len(cal.sessions("post")) == 33


def test_session_clock_times():
    s = cal.sessions("pre")[0]
    assert s.evening == date(2026, 10, 4) and s.trade_date == date(2026, 10, 5)
    assert s.blue_ocean_start.hour == 20 and s.overnight_start.hour == 21
    assert s.overnight_end.hour == 4 and s.overnight_end.date() == s.trade_date
    assert (s.regular_start.hour, s.regular_start.minute) == (9, 30)


def test_launch_is_first_settle_session():
    assert cal.sessions("settle", apply_exclusions=False)[0].evening == cal.LAUNCH_EVENING


# ------------------------------------------------------------- classification

@pytest.mark.parametrize("name,flag,expected", [
    ("NVIDIA Corporation - Common Stock", "N", "common"),
    ("Alphabet Inc. - Class A Common Stock", "N", "common"),
    ("Northern Trust Corporation - Common Stock", "N", "common"),
    ("United Airlines Holdings, Inc. - Common Stock", "N", "common"),
    ("Invesco QQQ Trust, Series 1", "Y", "etf"),
    ("Alibaba Group Holding Limited American Depositary Shares", "N", "adr"),
    ("Some SPAC Corp. - Warrant", "N", "other"),
    ("Bank Corp 5.25% Series B Preferred Stock", "N", "other"),
    ("Mystery Holdings Ltd.", "N", "review"),
    (None, None, "review"),
])
def test_classify(name, flag, expected):
    assert select_symbols.classify(name, flag) == expected


def test_to_dot_symbol():
    assert select_symbols.to_dot_symbol("BRK B") == "BRK.B"
    assert select_symbols.to_dot_symbol("NVDA") == "NVDA"


# ------------------------------------------------------------- dollar volume

def _bars(rows):
    df = pd.DataFrame(rows, columns=["ts", "symbol", "close", "volume"])
    df["ts"] = pd.to_datetime(df["ts"]).dt.tz_localize("America/New_York").dt.tz_convert("UTC")
    return df.set_index("ts").rename_axis("ts_event")


def test_dollar_volume_keeps_only_blue_ocean_hours():
    bars = _bars([
        ("2026-09-01 20:00", "AAA", 10.0, 100),   # in
        ("2026-09-02 03:59", "AAA", 10.0, 50),    # in
        ("2026-09-02 04:00", "AAA", 10.0, 999),   # out: session over
        ("2026-09-02 19:59", "AAA", 10.0, 999),   # out: not open yet
        ("2026-09-01 23:00", "BBB", 2.0, 1000),   # in
    ])
    out = select_symbols.dollar_volume_by_symbol(bars, "ohlcv-1m")
    assert out["AAA"] == pytest.approx(1500.0)
    assert out["BBB"] == pytest.approx(2000.0)
    assert list(out.index) == ["BBB", "AAA"]


def test_dollar_volume_from_trades():
    trades = pd.DataFrame({
        "ts_event": pd.to_datetime(["2026-09-02 01:00", "2026-09-02 14:00"]).tz_localize("UTC"),
        "symbol": ["AAA", "AAA"], "price": [10.0, 10.0], "size": [5, 5],
    })  # 01:00 UTC = 9 p.m. ET (in); 14:00 UTC = 10 a.m. ET (out)
    out = select_symbols.dollar_volume_by_symbol(trades, "trades")
    assert out["AAA"] == pytest.approx(50.0)


# --------------------------------------------------------------- list building

def test_build_lists_applies_class_and_price_rules():
    ranked = pd.DataFrame({
        "symbol": ["A", "B", "C", "D", "E", "F"],
        "dollar_volume": [600, 500, 400, 300, 200, 100],
        "security_class": ["common", "etf", "adr", "common", "common", "etf"],
        "price": [50.0, 30.0, 80.0, 4.99, 5.0, None],
    })
    stocks, etfs = select_symbols.build_lists(ranked, n_stocks=2, n_etfs=2)
    assert stocks["symbol"].tolist() == ["A", "E"]      # D is under $5, C is an ADR
    assert stocks["rank"].tolist() == [1, 2]
    assert etfs["symbol"].tolist() == ["B"]             # F has no price


def test_overrides_change_class_and_are_logged():
    ranked = pd.DataFrame({"symbol": ["TSM"], "security_class": ["review"], "class_source": ["rule"]})
    overrides = pd.DataFrame({"symbol": ["TSM"], "security_class": ["adr"], "reason": ["ADR, name lacks the word"]})
    out = select_symbols.apply_overrides(ranked, overrides)
    assert out.loc[0, "security_class"] == "adr"
    assert out.loc[0, "class_source"].startswith("override")


# ------------------------------------------------------------------ cost math

def test_spread_sample_and_scale_up():
    items = list(range(41))
    picked = quote_cost.spread_sample(items, 6)
    assert picked[0] == 0 and picked[-1] == 40 and len(picked) == 6
    assert quote_cost.spread_sample([1, 2], 6) == [1, 2]
    assert quote_cost.scale_up([1.0, 3.0], 41) == pytest.approx(82.0)


# ------------------------------------------------- end to end with a fake API

class _FakeStore:
    def __init__(self, df):
        self._df = df

    def to_df(self):
        return self._df


class _FakeMetadata:
    def __init__(self):
        self.cost_calls = 0

    def list_datasets(self):
        return ["OCEA.MEMOIR", "XNAS.ITCH", "EQUS.MINI"]

    def list_schemas(self, dataset):
        if dataset == "EQUS.MINI":
            return ["trades", "mbp-1", "ohlcv-1d"]          # no one-second quotes
        return ["trades", "mbp-1", "bbo-1s", "ohlcv-1m", "ohlcv-1h", "ohlcv-1d"]

    def get_dataset_range(self, dataset):
        return {"start": "2025-08-24T00:00:00.000000000Z", "end": "2026-11-21T00:00:00.000000000Z"}

    def get_cost(self, dataset, symbols, schema, start, end):
        self.cost_calls += 1
        n = 5000 if symbols == "ALL_SYMBOLS" else len(symbols)
        return 0.001 * n


class _FakeTimeseries:
    def __init__(self, n_common, n_etf):
        self.n_common, self.n_etf = n_common, n_etf

    def get_range(self, dataset, symbols, schema, start, end):
        if dataset == "OCEA.MEMOIR":
            rows = []
            for i in range(self.n_common):
                rows.append(("2026-09-01 21:00", f"S{i:03d}", 20.0, 10_000 - i))
            for i in range(self.n_etf):
                rows.append(("2026-09-01 21:00", f"E{i:03d}", 40.0, 9_000 - i))
            rows.append(("2026-09-01 21:00", "BRK B", 500.0, 10_000))
            rows.append(("2026-09-01 21:00", "ADRX", 30.0, 99_999))
            return _FakeStore(_bars(rows))
        closes = pd.DataFrame({"symbol": list(symbols), "close": 25.0})
        closes.loc[closes["symbol"] == "S000", "close"] = 3.0   # fails the $5 rule
        return _FakeStore(closes)


class _FakeClient:
    def __init__(self, n_common=230, n_etf=50):
        self.metadata = _FakeMetadata()
        self.timeseries = _FakeTimeseries(n_common, n_etf)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    import databento as db

    client = _FakeClient()
    monkeypatch.setattr(db, "Historical", lambda *a, **k: client)
    for module in (select_symbols, quote_cost):
        monkeypatch.setattr(module, "OUT_DIR", tmp_path / "selection")
    monkeypatch.setattr(select_symbols, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(select_symbols, "REF_DIR", tmp_path / "reference")
    (tmp_path / "reference").mkdir()

    nasdaq = ["Symbol|Security Name|Market Category|Test Issue|Financial Status|Round Lot Size|ETF|NextShares"]
    nasdaq += [f"S{i:03d}|Company {i} - Common Stock|Q|N|N|100|N|N" for i in range(230)]
    nasdaq += [f"E{i:03d}|Fund {i} ETF|G|N|N|100|Y|N" for i in range(50)]
    nasdaq += ["File Creation Time: 1121202616:00|||||||"]
    (tmp_path / "reference" / "nasdaqlisted.txt").write_text("\n".join(nasdaq))
    other = ["ACT Symbol|Security Name|Exchange|CQS Symbol|ETF|Round Lot Size|Test Issue|NASDAQ Symbol"]
    other += ["BRK.B|Berkshire Hathaway Inc. New Common Stock|N|BRK.B|N|100|N|BRK.B"]
    other += ["ADRX|Example Ltd American Depositary Shares|N|ADRX|N|100|N|ADRX"]
    other += ["File Creation Time: 1121202616:00|||||||"]
    (tmp_path / "reference" / "otherlisted.txt").write_text("\n".join(other))
    return tmp_path, client


def test_dry_run_downloads_nothing(workspace, monkeypatch, capsys):
    tmp_path, client = workspace
    monkeypatch.setattr(sys, "argv", ["select_symbols.py"])
    select_symbols.main()
    assert "Dry run only" in capsys.readouterr().out
    assert not (tmp_path / "selection").exists()


def test_cost_cap_blocks_download(workspace, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["select_symbols.py", "--download", "--max-cost", "1"])
    with pytest.raises(SystemExit):
        select_symbols.main()


def test_selection_then_quote_end_to_end(workspace, monkeypatch, capsys):
    tmp_path, client = workspace
    monkeypatch.setattr(sys, "argv", ["select_symbols.py", "--download"])
    select_symbols.main()

    stocks = pd.read_csv(tmp_path / "selection" / "stocks_100.csv")
    etfs = pd.read_csv(tmp_path / "selection" / "etfs_20.csv")
    assert len(stocks) == 100 and len(etfs) == 20
    assert "S000" not in set(stocks["symbol"])          # dropped by the $5 rule
    assert "ADRX" not in set(stocks["symbol"])          # ADR, despite the highest volume
    assert "BRK B" in set(stocks["symbol"])
    assert stocks.loc[stocks["symbol"] == "BRK B", "dot_symbol"].item() == "BRK.B"
    assert stocks["dollar_volume"].is_monotonic_decreasing
    assert (tmp_path / "selection" / "selection_meta.json").exists()

    # The public list names the same 120 symbols with the volume that ranked them, and no prices.
    registered = pd.read_csv(tmp_path / "selection" / "registered_symbols.csv")
    assert list(registered.columns) == select_symbols.REGISTERED_COLUMNS
    assert "price" not in registered.columns
    assert registered.loc[registered["group"] == "stock", "dollar_volume"].tolist() == stocks["dollar_volume"].tolist()
    assert registered.loc[registered["group"] == "stock", "symbol"].tolist() == stocks["symbol"].tolist()
    assert registered.loc[registered["group"] == "etf", "symbol"].tolist() == etfs["symbol"].tolist()
    meta = json.loads((tmp_path / "selection" / "selection_meta.json").read_text())
    assert meta["sha256"]["registered_symbols.csv"] == select_symbols.sha256(
        tmp_path / "selection" / "registered_symbols.csv")

    # Second run uses the cache: no new Blue Ocean cost quote, same lists.
    before = stocks["symbol"].tolist()
    select_symbols.main()
    assert pd.read_csv(tmp_path / "selection" / "stocks_100.csv")["symbol"].tolist() == before

    # --registered-only rebuilds the public list without touching the API.
    (tmp_path / "selection" / "registered_symbols.csv").unlink()
    monkeypatch.setattr(sys, "argv", ["select_symbols.py", "--registered-only"])
    select_symbols.main()
    assert len(pd.read_csv(tmp_path / "selection" / "registered_symbols.csv")) == 120

    monkeypatch.setattr(sys, "argv", ["quote_cost.py"])
    monkeypatch.setattr(quote_cost.time, "sleep", lambda s: None)
    quote_cost.main()
    out = capsys.readouterr().out
    assert "Blue Ocean + Regular hours (XNAS.ITCH)" in out
    assert "pricing mbp-1 instead" in out                # EQUS.MINI fallback is announced
    assert "Skipping EQUS.SIP" in out
    assert (tmp_path / "selection" / "cost_quote.json").exists()


def test_failed_reference_download_explains_the_manual_fix(tmp_path, monkeypatch):
    import requests

    def boom(*args, **kwargs):
        raise requests.ConnectionError("no route")

    monkeypatch.setattr(select_symbols.requests, "get", boom)
    with pytest.raises(SystemExit) as stop:
        select_symbols.download("https://example.invalid/file.txt", tmp_path / "file.txt")
    assert "save the file as" in str(stop.value)
    assert not (tmp_path / "file.txt").exists()


# ------------------------------------------------- symbol names on all-symbol pulls

def test_classify_handles_missing_name_from_a_failed_lookup():
    assert select_symbols.classify(float("nan"), float("nan")) == "review"


def _nameless_bars():
    bars = _bars([
        ("2026-09-01 21:00", None, 10.0, 100),   # UTC date 2026-09-02, id 7 -> AAA
        ("2026-09-02 21:00", None, 10.0, 100),   # UTC date 2026-09-03, id 7 -> BBB (id reused)
        ("2026-09-02 22:00", None, 5.0, 10),     # id 9 -> BRK B
    ])
    bars["instrument_id"] = [7, 7, 9]
    return bars


SYMBOLOGY = {
    "result": {
        "AAA": [{"d0": "2026-09-02", "d1": "2026-09-03", "s": "7"}],
        "BBB": [{"d0": "2026-09-03", "d1": "2026-09-04", "s": "7"}],
        "BRK B": [{"d0": "2026-09-01", "d1": "2026-10-02", "s": "9"}],
    },
    "symbols": ["ALL_SYMBOLS"], "stype_in": "raw_symbol", "stype_out": "instrument_id",
    "start_date": "2026-09-01", "end_date": "2026-10-02",
    "partial": [], "not_found": [], "message": "OK", "status": 0,
}


def test_fill_symbols_maps_by_id_and_date():
    bars = _nameless_bars()
    assert not select_symbols.has_symbols(bars)
    named = select_symbols.fill_symbols(bars, SYMBOLOGY)
    assert named["symbol"].tolist() == ["AAA", "BBB", "BRK B"]
    assert select_symbols.has_symbols(named)


def test_fill_symbols_from_definitions_fallback():
    bars = _nameless_bars()
    definitions = pd.DataFrame({
        "ts_recv": pd.to_datetime(["2026-09-02 00:00", "2026-09-03 00:00", "2026-09-03 00:00"]).tz_localize("UTC"),
        "instrument_id": [7, 7, 9],
        "raw_symbol": ["AAA", "BBB", "BRK B"],
    }).set_index("ts_recv")
    named = select_symbols.fill_symbols_from_definitions(bars, definitions)
    assert named["symbol"].tolist() == ["AAA", "BBB", "BRK B"]
    assert named.index.name == "ts_event"
    assert select_symbols.dollar_volume_by_symbol(named, "ohlcv-1m")["AAA"] == pytest.approx(1000.0)


def test_empty_candidate_list_makes_no_api_call():
    class Exploding:
        def __getattr__(self, name):
            raise AssertionError("the API must not be called with an empty symbol list")

    assert select_symbols.fetch_september_closes(Exploding(), [], max_cost=1.0).empty


def test_nameless_download_is_resolved_end_to_end(workspace, monkeypatch, capsys):
    tmp_path, client = workspace
    real_get_range = client.timeseries.get_range

    def nameless(dataset, symbols, schema, start, end):
        store = real_get_range(dataset, symbols, schema, start, end)
        if dataset != "OCEA.MEMOIR":
            return store
        df = store.to_df()
        names = sorted(df["symbol"].unique())
        ids = {name: i + 1 for i, name in enumerate(names)}
        df["instrument_id"] = df["symbol"].map(ids)
        client.mapping = {
            "result": {n: [{"d0": "2026-09-01", "d1": "2026-10-02", "s": str(i)}] for n, i in ids.items()},
            **{k: v for k, v in SYMBOLOGY.items() if k != "result"},
        }
        df["symbol"] = None
        return _FakeStore(df)

    class _Symbology:
        def resolve(self, **kwargs):
            assert kwargs["symbols"] == "ALL_SYMBOLS" and kwargs["stype_out"] == "instrument_id"
            return client.mapping

    client.timeseries.get_range = nameless
    client.symbology = _Symbology()
    monkeypatch.setattr(sys, "argv", ["select_symbols.py", "--download"])
    select_symbols.main()
    out = capsys.readouterr().out
    assert "Resolving them" in out and "Classified:" in out
    stocks = pd.read_csv(tmp_path / "selection" / "stocks_100.csv")
    assert len(stocks) == 100 and "BRK B" in set(stocks["symbol"])
    # The repaired cache has names, so a re-run does not resolve again.
    select_symbols.main()
    assert "Resolving them" not in capsys.readouterr().out
