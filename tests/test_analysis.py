"""Offline tests for the measures, the statistics, the hypothesis tests and the pilot.

Everything runs on made-up data with known answers. No API key or network needed.
"""

from __future__ import annotations

import sys
import zlib
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import analyze
import build_panel
import measures as m
import pilot
import stats
import study_calendar as cal
import study_data as sd

T0 = pd.Timestamp("2026-09-23 00:00:00", tz="UTC")   # 8:00 p.m. ET on September 22


def quote_rows(rows):
    """rows: (seconds after T0, bid, ask)."""
    return pd.DataFrame({
        "ts": [T0 + pd.Timedelta(seconds=s) for s, _, _ in rows],
        "bid_px_00": [b for _, b, _ in rows], "ask_px_00": [a for _, _, a in rows],
    })


# ------------------------------------------------------------------- measures

def test_grid_has_one_row_per_second():
    session = pilot.PILOT_SESSION
    assert len(m.second_grid(session.blue_ocean_start, session.overnight_end)) == 8 * 3600
    assert len(m.second_grid(session.regular_start, session.regular_end)) == int(6.5 * 3600)


def test_quotes_carry_forward_until_the_next_row():
    grid = m.second_grid(T0, T0 + pd.Timedelta(seconds=200))
    g = m.add_validity(m.quotes_on_grid(quote_rows([(5, 10.00, 10.10), (100, 10.00, 10.20)]), grid))
    assert not g["valid"].iloc[:4].any()                      # seconds 1-4: no quote yet
    assert g["valid"].iloc[4:].all()
    assert g["spread_bps"].iloc[4] == pytest.approx(0.10 / 10.05 * 1e4)
    assert g["spread_bps"].iloc[98] == pytest.approx(0.10 / 10.05 * 1e4)   # second 99 still the first quote
    assert g["spread_bps"].iloc[99] == pytest.approx(0.20 / 10.10 * 1e4)   # second 100 takes the new one


def test_spread_is_time_weighted_and_coverage_counts_valid_seconds():
    grid = m.second_grid(T0, T0 + pd.Timedelta(seconds=200))
    g = m.add_validity(m.quotes_on_grid(quote_rows([(5, 10.00, 10.10), (100, 10.00, 10.20)]), grid))
    spread, coverage = m.spread_stats(g, T0, T0 + pd.Timedelta(seconds=200))
    expected = (95 * 0.10 / 10.05 + 101 * 0.20 / 10.10) / 196 * 1e4
    assert spread == pytest.approx(expected)
    assert coverage == pytest.approx(196 / 200)


def test_a_row_before_the_window_sets_the_opening_state():
    grid = m.second_grid(T0, T0 + pd.Timedelta(seconds=10))
    g = m.add_validity(m.quotes_on_grid(quote_rows([(-60, 20.0, 20.02)]), grid))
    assert g["valid"].all()


def test_cleaning_rule_drops_crossed_locked_wide_and_one_sided_quotes():
    grid = m.second_grid(T0, T0 + pd.Timedelta(seconds=5))
    rows = [(1, 10.0, 9.9), (2, 10.0, 10.0), (3, 10.0, 11.0), (4, np.nan, 10.1), (5, 10.0, 10.01)]
    g = m.add_validity(m.quotes_on_grid(quote_rows(rows), grid))
    assert g["valid"].tolist() == [False, False, False, False, True]


def test_best_of_takes_highest_bid_and_lowest_ask_across_venues():
    grid = m.second_grid(T0, T0 + pd.Timedelta(seconds=3))
    a = m.quotes_on_grid(quote_rows([(1, 10.00, 10.10)]), grid)
    b = m.quotes_on_grid(quote_rows([(2, 10.02, 10.20)]), grid)
    best = m.best_of([a, b])
    assert best["bid"].tolist() == [10.00, 10.02, 10.02]
    assert best["ask"].tolist() == [10.10, 10.10, 10.10]
    empty = m.quotes_on_grid(None, grid)
    assert m.best_of([a, empty])["bid"].tolist() == [10.0, 10.0, 10.0]


def test_boundary_price_uses_midpoint_then_falls_back_to_a_print():
    grid = m.second_grid(T0, T0 + pd.Timedelta(seconds=1000))
    g = m.add_validity(m.quotes_on_grid(quote_rows([(10, 10.0, 10.2), (400, np.nan, np.nan)]), grid))
    assert m.boundary_price(g, T0 + pd.Timedelta(seconds=300), None, "price") == (pytest.approx(10.1), "mid")
    # At second 1000 the last valid midpoint is 601 seconds old: outside the 5-minute rule.
    prints = pd.DataFrame({"ts": [T0 + pd.Timedelta(seconds=900)], "price": [10.3]})
    assert m.boundary_price(g, T0 + pd.Timedelta(seconds=1000), prints, "price") == (pytest.approx(10.3), "print")
    price, source = m.boundary_price(g, T0 + pd.Timedelta(seconds=1000), None, "price")
    assert np.isnan(price) and source == "none"


def test_effective_spread_uses_the_midpoint_before_each_trade():
    grid = m.second_grid(T0, T0 + pd.Timedelta(seconds=100))
    g = m.add_validity(m.quotes_on_grid(quote_rows([(1, 10.0, 10.2), (50, 10.2, 10.4)]), grid))
    trades = pd.DataFrame({
        "ts": [T0 + pd.Timedelta(seconds=10.5), T0 + pd.Timedelta(seconds=50.0), T0 + pd.Timedelta(seconds=60.2)],
        "price": [10.2, 10.2, 10.3], "size": [100, 100, 200],
    })
    eff, n, volume, median = m.effective_spread(trades, g, T0, T0 + pd.Timedelta(seconds=100))
    # Trade 1 against mid 10.1; trade 2 at exactly second 50 still sees the old mid 10.1; trade 3 sees 10.3.
    expected = (2 * 0.1 / 10.1 * 100 + 2 * 0.1 / 10.1 * 100 + 0.0 * 200) / 400 * 1e4
    assert (n, volume) == (3, 400.0)
    assert eff == pytest.approx(expected)
    assert median == pytest.approx(2 * 0.1 / 10.1 * 1e4)       # two of the three trades sit there


def test_one_large_sweep_moves_the_weighted_figure_but_not_the_median():
    grid = m.second_grid(T0, T0 + pd.Timedelta(seconds=100))
    g = m.add_validity(m.quotes_on_grid(quote_rows([(1, 10.0, 10.02)]), grid))
    ts = [T0 + pd.Timedelta(seconds=10 + i) for i in range(9)] + [T0 + pd.Timedelta(seconds=50.5)]
    trades = pd.DataFrame({"ts": ts, "price": [10.02] * 9 + [10.11], "size": [10] * 9 + [5000]})
    eff, _, _, median = m.effective_spread(trades, g, T0, T0 + pd.Timedelta(seconds=100))
    assert median == pytest.approx(2 * 0.01 / 10.01 * 1e4)     # about 20 bps: the ordinary trades
    assert eff > 9 * median                                    # about 196 bps: the sweep dominates


def test_relative_spread_applies_the_coverage_rule():
    assert m.relative_spread(20.0, 0.30, 10.0) == pytest.approx(np.log(2.0))
    assert np.isnan(m.relative_spread(20.0, 0.24, 10.0))
    assert np.isnan(m.relative_spread(np.nan, 0.9, 10.0))


def test_realized_volatility_matches_the_formula():
    bars = pd.DataFrame({"ts": pd.date_range(T0, periods=4, freq="1min"), "close": [100.0, 101.0, 100.0, 102.0]})
    expected = np.sqrt(np.log(1.01) ** 2 + np.log(100 / 101) ** 2 + np.log(1.02) ** 2)
    assert m.realized_volatility(bars) == pytest.approx(expected)


# ----------------------------------------------------------------- statistics

def _regression_data(seed=0, n_stock=30, n_day=40):
    rng = np.random.default_rng(seed)
    stock = np.repeat(np.arange(n_stock), n_day)
    day = np.tile(np.arange(n_day), n_stock)
    x = rng.normal(size=n_stock * n_day) + rng.normal(size=n_day)[day]
    e = rng.normal(size=n_stock * n_day) + rng.normal(size=n_stock)[stock] + rng.normal(size=n_day)[day]
    y = 1.0 + 0.5 * x + e
    return y, np.column_stack([np.ones_like(x), x]), stock, day


def test_one_way_clustering_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.api")
    y, X, stock, _ = _regression_data()
    ours = stats.ols_cluster(y, X, ["const", "x"], [stock])
    ref = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": stock})
    assert ours["terms"]["x"]["coef"] == pytest.approx(ref.params[1])
    assert ours["terms"]["x"]["se"] == pytest.approx(ref.bse[1], rel=1e-8)


def test_two_way_clustering_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.api")
    y, X, stock, day = _regression_data(seed=3)
    ours = stats.ols_cluster(y, X, ["const", "x"], [stock, day])
    ref = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": np.column_stack([stock, day])})
    assert ours["terms"]["x"]["se"] == pytest.approx(ref.bse[1], rel=1e-8)
    assert ours["dof"] == 29


def test_holm_adjustment_on_a_worked_example():
    adjusted = stats.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adjusted == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})
    assert stats.holm({"a": 0.5, "b": 0.9})["b"] == pytest.approx(1.0)


def test_paired_t_matches_scipy_and_bootstrap_is_repeatable():
    from scipy import stats as sps

    d = np.random.default_rng(1).normal(0.02, 0.05, size=80)
    ours = stats.paired_t(d)
    ref = sps.ttest_1samp(d, 0.0)
    assert ours["t"] == pytest.approx(ref.statistic) and ours["p"] == pytest.approx(ref.pvalue)
    first, second = stats.bootstrap_mean_ci(d), stats.bootstrap_mean_ci(d)
    assert first == second and first["ci_low"] < d.mean() < first["ci_high"]


# ----------------------------------------------------------- hypothesis tests

def simulate_panel(spread_shift=0.0, share_pre=0.05, share_post=0.05, slope_pre=-0.4, slope_post=-0.4,
                   n_stocks=60, seed=7) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stock-night panels with known effects built in."""
    rng = np.random.default_rng(seed)
    frames = {}
    for window, post, share, slope in (("pre", 0, share_pre, slope_pre), ("post", 1, share_post, slope_post)):
        rows = []
        for s in cal.sessions(window):
            market = rng.normal(0, 0.05)
            for i in range(n_stocks):
                r24 = rng.normal(0, 0.02)
                r_on = share * r24 + rng.normal(0, 0.002)
                rows.append({
                    "window": window, "group": "stock", "rank": i + 1, "symbol": f"S{i:03d}",
                    "evening": s.evening.isoformat(), "trade_date": s.trade_date.isoformat(), "post": post,
                    "rel_spread": 0.5 + 0.01 * i + spread_shift * post + market + rng.normal(0, 0.15),
                    "rel_spread_boats": 0.5 + 0.01 * i + market + rng.normal(0, 0.15),
                    "rel_spread_8pm_boats": 0.6 + 0.01 * i + market + rng.normal(0, 0.15),
                    "r_24h": r24, "r_on": r_on, "r_day": slope * r_on + rng.normal(0, 0.01),
                    "rv_prev": abs(rng.normal(0.02, 0.005)),
                    "qs_on": 20.0, "cov_on": 0.8, "eff_on": 15.0, "eff_on_median": 12.0,
                    "volume_on": 1e4, "volume_reg": 1e6,
                    "src_21": "mid", "src_04": "mid", "src_close": "mid",
                })
        frames[window] = pd.DataFrame(rows)
    return frames["pre"], frames["post"]


def flat_vix(pre, post):
    days = pd.to_datetime(pd.concat([pre, post])["trade_date"]).dt.date
    span = pd.date_range(min(days) - timedelta(days=10), max(days))
    return pd.Series(20.0 + np.sin(np.arange(len(span))), index=[d.date() for d in span])


def test_real_effects_are_recovered_and_confirmed():
    pre, post = simulate_panel(spread_shift=-0.25, share_post=0.12, slope_post=0.0)
    res = analyze.run_all(pre, post, None, flat_vix(pre, post))["primary"]
    assert res["H1"]["coef"] == pytest.approx(-0.25, abs=0.06) and res["H1"]["verdict"] == "confirmed"
    assert res["H2"]["coef"] == pytest.approx(0.07, abs=0.02) and res["H2"]["verdict"] == "confirmed"
    assert res["H3"]["coef"] == pytest.approx(0.40, abs=0.08) and res["H3"]["verdict"] == "confirmed"
    assert res["H3"]["pre_slope"] == pytest.approx(-0.40, abs=0.08)


def test_h3_has_no_reading_when_there_was_no_reversal_before_launch():
    # Overnight moves continued before launch (slope +0.2) and continued more after (+0.6).
    # The interaction is large and positive, but it is not "less reversal".
    pre, post = simulate_panel(slope_pre=0.2, slope_post=0.6)
    h3 = analyze.run_all(pre, post, None, flat_vix(pre, post))["primary"]["H3"]
    assert h3["coef"] == pytest.approx(0.40, abs=0.08) and h3["pre_slope"] > 0
    assert h3["verdict"] == "not testable" and "no reversal" in h3["note"]


def test_no_effect_is_not_confirmed():
    pre, post = simulate_panel()
    res = analyze.run_all(pre, post, None, flat_vix(pre, post))
    assert [res["primary"][h]["verdict"] for h in ("H1", "H2", "H3")] == ["not confirmed"] * 3
    placebo = res["checks"]["placebo_launch"]
    assert all(placebo[h]["verdict"] == "not confirmed" for h in ("H1", "H2", "H3"))


def test_wrong_direction_is_reported_as_contradicted():
    pre, post = simulate_panel(spread_shift=+0.25, share_post=-0.05, slope_post=-0.9)
    res = analyze.run_all(pre, post, None, flat_vix(pre, post))["primary"]
    assert [res[h]["verdict"] for h in ("H1", "H2", "H3")] == ["contradicted"] * 3


def test_significant_but_small_effect_is_not_confirmed():
    assert analyze.verdict(-0.05, 0.001, -1, analyze.H1_MIN_EFFECT) == "not confirmed"   # only 5% narrower
    assert analyze.verdict(-0.11, 0.001, -1, analyze.H1_MIN_EFFECT) == "confirmed"
    assert analyze.verdict(-0.11, 0.20, -1, analyze.H1_MIN_EFFECT) == "not confirmed"
    assert analyze.verdict(+0.11, 0.001, -1, analyze.H1_MIN_EFFECT) == "contradicted"
    assert analyze.verdict(float("nan"), 0.001, -1, analyze.H1_MIN_EFFECT) == "not testable"


def test_checks_run_and_untreated_hour_sees_the_treated_effect():
    pre, post = simulate_panel(spread_shift=-0.25)
    post["rel_spread_boats"] -= 0.25                      # treated hours improve on Blue Ocean too
    res = analyze.run_all(pre, post, None, flat_vix(pre, post))["checks"]
    assert res["untreated_hour"]["coef"] == pytest.approx(-0.25, abs=0.06)
    assert res["venue_held_fixed"]["coef"] == pytest.approx(-0.25, abs=0.06)
    assert abs(res["dose_top50_vs_rest"]["coef"]) < 0.08  # no dose effect was built in
    assert "skipped" in res["earnings_nights_excluded"]
    assert "error" in res["etfs"]["H1"] or res["etfs"]["H1"]["verdict"] == "not testable"


def test_price_discovery_share_formula():
    d = pd.DataFrame({"r_24h": [0.02, -0.01] * 6, "r_on": [0.004, -0.001] * 6})
    assert analyze.weighted_price_contribution(d) == pytest.approx((0.004 + 0.001) / 0.03)
    assert np.isnan(analyze.weighted_price_contribution(d.head(4)))   # under 10 valid days


def test_split_days_leave_the_return_tests_and_big_moves_are_listed():
    pre, post = simulate_panel()
    split_day = post["trade_date"].iloc[0]
    hit = (post["symbol"] == "S000") & (post["trade_date"] == split_day)
    post.loc[hit, "r_24h"] = -2.30                        # a 10-for-1 split looks like a 90% fall
    other = (post["symbol"] == "S001") & (post["trade_date"] == split_day)
    post.loc[other, "r_24h"] = 0.55                       # a real 73% jump: listed, not removed
    actions = pd.DataFrame({"symbol": ["S000"], "trade_date": [split_day], "reason": ["10-for-1 split"]})
    res = analyze.run_all(pre, post, None, flat_vix(pre, post), actions)["descriptive"]["post"]
    assert res["corporate_action_days_removed"] == 1
    assert len(res["large_moves_to_review"]) == 1 and res["large_moves_to_review"][0].startswith("S001")
    cleaned = analyze.drop_corporate_action_days(post, actions)
    assert cleaned.loc[hit, ["r_24h", "r_on", "r_day"]].isna().all().all()
    assert cleaned.loc[hit, "rel_spread"].notna().all()   # the spread measure is kept


def test_report_renders():
    pre, post = simulate_panel(spread_shift=-0.25)
    text = analyze.format_report(analyze.run_all(pre, post, None, flat_vix(pre, post)))
    assert "| H1 |" in text and "confirmed" in text


# ------------------------------------------------- data layer and end to end

def test_registration_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(sd, "REGISTERED_FILE", tmp_path / "REGISTERED.txt")
    with pytest.raises(SystemExit):
        sd.require_registration("pre")
    sd.require_registration("pilot")                       # the pilot never needs it
    (tmp_path / "REGISTERED.txt").write_text("https://osf.io/example 2026-12-04")
    sd.require_registration("pre")


def test_requests_cover_both_days_and_the_untreated_hour():
    session = pilot.PILOT_SESSION
    requests = sd.all_requests([session], "pre")
    overnight = [r for r in requests if r.role == "overnight"]
    assert {r.schema for r in overnight} == {"bbo-1s", "trades"}
    assert all(r.start.hour == 20 and r.end.hour == 4 for r in overnight)
    assert sd.regular_days([session]) == [date(2026, 9, 22), date(2026, 9, 23)]
    post = sd.overnight_requests(session, "post")
    assert {r.dataset for r in post} == {"OCEA.MEMOIR", "XNAS.ITCH"}
    assert [r.start.hour for r in post if r.dataset == "XNAS.ITCH"] == [21, 21]


class FakeMarket:
    """Stands in for the Databento client: deterministic quotes, trades and bars."""

    def __init__(self):
        self.metadata, self.timeseries, self.calls = self, self, 0

    def get_cost(self, dataset, symbols, schema, start, end):
        return 0.01 * len(symbols)

    def get_range(self, dataset, symbols, schema, start, end):
        self.calls += 1
        start, end = pd.Timestamp(start).tz_convert("UTC"), pd.Timestamp(end).tz_convert("UTC")
        frames = []
        for k, sym in enumerate(symbols):
            rng = np.random.default_rng(zlib.crc32(f"{sym.replace(' ', '.')}|{start.date()}|{schema}".encode()))
            base = 50.0 + 10 * k
            half = 0.02 if dataset == sd.REGULAR else 0.06            # overnight is wider
            if schema == sd.QUOTES:
                ts = pd.date_range(start + pd.Timedelta(seconds=1), end, freq="7s")
                mid = base * np.exp(np.cumsum(rng.normal(0, 2e-5, len(ts))))
                frame = pd.DataFrame({"ts_event": ts, "bid_px_00": mid - half, "ask_px_00": mid + half,
                                      "symbol": sym}, index=pd.Index(ts, name="ts_recv"))
            elif schema == sd.TRADES:
                ts = pd.date_range(start + pd.Timedelta(seconds=30), end, freq="97s")
                frame = pd.DataFrame({"ts_event": ts, "price": base + rng.choice([-half, half], len(ts)),
                                      "size": 100, "symbol": sym}, index=pd.Index(ts, name="ts_recv"))
            else:
                ts = pd.date_range(start, end, freq="1min", inclusive="left")
                close = base * np.exp(np.cumsum(rng.normal(0, 3e-4, len(ts))))
                frame = pd.DataFrame({"open": close, "high": close, "low": close, "close": close,
                                      "volume": 1000, "symbol": sym}, index=pd.Index(ts, name="ts_event"))
            frames.append(frame)
        combined = pd.concat(frames).sort_index(kind="stable")

        class Store:
            def to_df(self_inner):
                return combined

        return Store()


@pytest.fixture
def fake_study(tmp_path, monkeypatch):
    monkeypatch.setattr(sd, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(sd, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(sd, "LIST_DIR", tmp_path / "selection")
    (tmp_path / "selection").mkdir()
    stocks = pd.DataFrame({"group": "stock", "rank": range(1, 11), "symbol": [f"S{i}" for i in range(9)] + ["BRK B"],
                           "dot_symbol": [f"S{i}" for i in range(9)] + ["BRK.B"]})
    etfs = pd.DataFrame({"group": "etf", "rank": range(1, 6), "symbol": [f"E{i}" for i in range(5)],
                         "dot_symbol": [f"E{i}" for i in range(5)]})
    pd.concat([stocks, etfs]).to_csv(tmp_path / "selection" / "registered_symbols.csv", index=False)
    return tmp_path, FakeMarket()


def test_panel_builds_end_to_end_and_uses_the_cache(fake_study):
    tmp_path, client = fake_study
    store = sd.Store(client, sd.load_symbols())
    panel = build_panel.build("pilot", [pilot.PILOT_SESSION], store, "pre")
    assert len(panel) == 15 and panel["symbol"].is_unique and "BRK.B" in set(panel["symbol"])
    row = panel.iloc[0]
    assert row["qs_on"] == pytest.approx(2 * 0.06 / 50.0 * 1e4, rel=0.02)     # overnight: 12 cents on $50
    assert row["qs_reg"] == pytest.approx(2 * 0.02 / 50.0 * 1e4, rel=0.02)    # daytime: 4 cents on $50
    assert row["rel_spread"] == pytest.approx(np.log(3.0), abs=0.02)
    assert row["cov_on"] > 0.99 and row["cov_reg"] > 0.99
    assert row["eff_on"] == pytest.approx(2 * 0.06 / 50.0 * 1e4, rel=0.05)    # trades print at the quotes
    assert panel["post"].eq(0).all()
    calls = client.calls
    build_panel.build("pilot", [pilot.PILOT_SESSION], store, "pre")
    assert client.calls == calls                                              # second run reads the cache


def test_pilot_dry_run_then_buy(fake_study, monkeypatch, capsys):
    tmp_path, client = fake_study
    import databento as db

    monkeypatch.setattr(db, "Historical", lambda *a, **k: client)
    monkeypatch.setattr(sys, "argv", ["pilot.py", "--all"])
    pilot.main()
    assert "Nothing downloaded" in capsys.readouterr().out and client.calls == 0

    monkeypatch.setattr(sys, "argv", ["pilot.py", "--all", "--buy"])
    pilot.main()
    out = capsys.readouterr().out
    assert "PILOT PASSED" in out, out
    assert (tmp_path / "results" / "pilot_panel.csv").exists()


def test_pilot_cost_cap(fake_study, monkeypatch):
    tmp_path, client = fake_study
    import databento as db

    monkeypatch.setattr(db, "Historical", lambda *a, **k: client)
    monkeypatch.setattr(sys, "argv", ["pilot.py", "--all", "--buy", "--max-cost", "0.01"])
    with pytest.raises(SystemExit):
        pilot.main()
    assert client.calls == 0


def test_benchmark_comparison_runs_on_both_sources(fake_study, monkeypatch, capsys):
    import compare_benchmarks
    import databento as db

    tmp_path, client = fake_study
    monkeypatch.setattr(db, "Historical", lambda *a, **k: client)
    monkeypatch.setattr(sys, "argv", ["compare_benchmarks.py", "--all"])
    compare_benchmarks.main()
    assert "Nothing downloaded" in capsys.readouterr().out and client.calls == 0
    monkeypatch.setattr(sys, "argv", ["compare_benchmarks.py", "--all", "--buy"])
    compare_benchmarks.main()
    out = capsys.readouterr().out
    assert "Median ratio of Nasdaq-only to blended spread" in out and "BRK.B" in out
