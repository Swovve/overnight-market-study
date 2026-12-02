"""Offline tests for earnings_dates.py. No network: the SEC is replaced by a
fake that returns pages in the same shape as the real ones."""
import sys
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import earnings_dates as ed  # noqa: E402
from study_calendar import ET  # noqa: E402


def et(text: str) -> datetime:
    return datetime.strptime(text, "%Y-%m-%d %H:%M:%S").replace(tzinfo=ET)


@pytest.mark.parametrize("moment, expected", [
    ("2026-11-02 16:30:23", date(2026, 11, 3)),   # Monday after the close -> Tuesday
    ("2026-11-03 07:00:00", date(2026, 11, 3)),   # Tuesday before the open -> Tuesday
    ("2026-11-03 16:00:00", date(2026, 11, 3)),   # exactly at the close still counts
    ("2026-11-03 16:00:01", date(2026, 11, 4)),   # one second later rolls forward
    ("2026-11-06 17:00:00", date(2026, 11, 9)),   # Friday evening -> Monday
    ("2026-11-07 10:00:00", date(2026, 11, 9)),   # Saturday -> Monday
    ("2026-11-25 16:30:00", date(2026, 11, 27)),  # Wednesday evening skips Thanksgiving
    ("2027-01-15 16:05:00", date(2027, 1, 19)),   # Friday evening skips the Monday holiday
])
def test_release_maps_to_the_first_close_at_or_after_it(moment, expected):
    assert ed.trade_date_for(et(moment)) == expected


def test_acceptance_stamp_is_read_as_utc_in_winter_and_summer():
    winter = ed.parse_accepted("2026-11-02T21:30:23.000Z").astimezone(ET)
    assert winter.strftime("%Y-%m-%d %H:%M:%S") == "2026-11-02 16:30:23"   # UTC-5
    summer = ed.parse_accepted("2026-07-30T20:30:00.000Z").astimezone(ET)
    assert summer.strftime("%H:%M") == "16:30"                             # UTC-4


@pytest.mark.parametrize("text, ok", [
    ("jane@gmail.com", True), ("a.b@school.edu", True),
    ("YOUR_EMAIL", False), ("", False), (None, False), ("jane@gmail", False), ("jane doe@gmail.com", False),
])
def test_placeholder_or_blank_email_is_caught_before_any_request(text, ok):
    assert ed.valid_email(text) is ok


def test_share_class_symbols_use_the_sec_spelling():
    assert ed.sec_ticker("BRK.B") == "BRK-B"
    assert ed.sec_ticker("aapl") == "AAPL"


def page(rows):
    """A filings block in EDGAR's layout: one list per field."""
    keys = ["accessionNumber", "filingDate", "acceptanceDateTime", "form", "items"]
    return {key: [row[i] for row in rows] for i, key in enumerate(keys)}


class FakeSEC:
    def __init__(self):
        self.calls = []
        self.pages = {
            ed.TICKERS_URL: {
                "0": {"cik_str": 1, "ticker": "AAA", "title": "Alpha"},
                "1": {"cik_str": 2, "ticker": "BRK-B", "title": "Berkshire"},
                "2": {"cik_str": 3, "ticker": "BANK", "title": "Heavy filer"},
            },
            ed.SUBMISSIONS_URL.format(cik=1): {"filings": {"files": [], "recent": page([
                ("0001-26-000009", "2026-11-09", "2026-11-09T21:30:40.000Z", "8-K", "8.01,9.01"),   # not earnings
                ("0001-26-000008", "2026-11-02", "2026-11-02T21:30:23.000Z", "8-K", "2.02,9.01"),   # after close
                ("0001-26-000007", "2026-11-03", "2026-11-03T12:00:00.000Z", "8-K/A", "2.02"),      # amendment
                ("0001-26-000006", "2026-10-30", "2026-10-30T11:05:00.000Z", "10-Q", ""),
                ("0001-26-000001", "2026-07-30", "2026-07-30T20:30:00.000Z", "8-K", "2.02,9.01"),   # before range
            ])}},
            ed.SUBMISSIONS_URL.format(cik=2): {"filings": {"files": [], "recent": page([
                ("0002-26-000004", "2026-11-07", "2026-11-07T13:00:00.000Z", "8-K", "2.02"),        # Saturday 8 a.m.
                ("0002-26-000003", "2026-10-20", "2026-10-20T08:30:00.000Z", "8-K", "2.02"),        # 4:30 a.m. ET
            ])}},
            # A bank whose newest page is all prospectus filings; earnings sit on an older page.
            ed.SUBMISSIONS_URL.format(cik=3): {"filings": {
                "recent": page([("0003-26-009999", "2026-11-20", "2026-11-20T15:00:00.000Z", "424B2", "")]),
                "files": [
                    {"name": "CIK0000000003-submissions-001.json", "filingFrom": "2026-08-01", "filingTo": "2026-11-15"},
                    {"name": "CIK0000000003-submissions-002.json", "filingFrom": "2026-01-01", "filingTo": "2026-07-31"},
                ]}},
            ed.OLDER_URL.format(name="CIK0000000003-submissions-001.json"): page([
                ("0003-26-000500", "2026-10-13", "2026-10-13T10:45:00.000Z", "8-K", "2.02,7.01,9.01"),  # 6:45 a.m. ET
            ]),
        }

    def __call__(self, url, email):
        self.calls.append(url)
        return self.pages[url]


@pytest.fixture
def study(tmp_path, monkeypatch):
    monkeypatch.setattr(ed, "MANUAL_FILE", tmp_path / "earnings_manual.csv")
    return tmp_path


def test_build_keeps_only_earnings_filings_in_range(study):
    sec = FakeSEC()
    table, missing = ed.build(["AAA", "BRK.B", "BANK", "FRGN"], date(2026, 10, 4), date(2026, 12, 3), "me@example.com", sec)

    got = {(r.symbol, r.trade_date): r for r in table.itertuples()}
    assert set(got) == {("AAA", "2026-11-03"), ("BRK.B", "2026-11-09"), ("BRK.B", "2026-10-20"), ("BANK", "2026-10-13")}
    assert got[("AAA", "2026-11-03")].accepted_et == "2026-11-02 16:30:23"
    assert got[("AAA", "2026-11-03")].reference == "0001-26-000008"

    # A 4:30 a.m. acceptance is outside EDGAR's hours, so it is flagged for a look.
    assert got[("BRK.B", "2026-10-20")].note == "outside EDGAR hours, check"
    assert got[("BRK.B", "2026-11-09")].note == ""

    # The foreign filer has no 8-K and is reported for a hand entry.
    assert missing == ["FRGN"]

    # The bank's older page was read; the page that ends before the range was not.
    assert ed.OLDER_URL.format(name="CIK0000000003-submissions-001.json") in sec.calls
    assert ed.OLDER_URL.format(name="CIK0000000003-submissions-002.json") not in sec.calls


def test_hand_entries_follow_the_same_rule(study):
    pd.DataFrame({
        "symbol": ["FRGN", "FRGN"],
        "released_et": ["2026-11-04 16:05", "2026-06-01 08:00"],
        "link": ["https://example.com/q3", "https://example.com/q1"],
    }).to_csv(study / "earnings_manual.csv", index=False)

    table, missing = ed.build(["AAA", "FRGN"], date(2026, 10, 4), date(2026, 12, 3), "me@example.com", FakeSEC())
    hand = table[table["symbol"] == "FRGN"]
    assert hand["trade_date"].tolist() == ["2026-11-05"]          # after the close -> next day; June is out of range
    assert hand["source"].tolist() == ["company press release"]
    assert missing == []


def test_output_matches_what_the_analysis_reads(study):
    table, _ = ed.build(["AAA"], date(2026, 10, 4), date(2026, 12, 3), "me@example.com", FakeSEC())
    assert list(table.columns) == ed.COLUMNS
    keys = set(zip(table["symbol"], table["trade_date"]))
    assert ("AAA", "2026-11-03") in keys
