# Overnight trading launch study

Code for a pre-registered event study of the December 6, 2026 launch of
on-exchange overnight trading in U.S. stocks. The plan is in the
pre-registration document; this repository holds the code it refers to.

## What is here

| File | What it does | Costs money? |
| --- | --- | --- |
| `study_calendar.py` | Study windows, session times, holiday exclusions | No |
| `select_symbols.py` | Ranks September 2026 Blue Ocean volume and freezes the 100-stock and 20-ETF lists | Small, capped |
| `quote_cost.py` | Prices data without buying it | No |
| `study_data.py` | Decides what to download, caches it, blocks study data until registration | No |
| `measures.py` | Every per-night measure: spreads, coverage, boundary prices, returns | No |
| `build_panel.py` | Builds the stock-night panel for a window | Yes, capped, only with `--buy` |
| `stats.py` | Clustered regression, Holm adjustment, paired test, bootstrap | No |
| `analyze.py` | Runs H1 to H3 and the pre-specified checks, writes the report | No |
| `earnings_dates.py` | Builds the list of earnings nights from SEC filing times | No |
| `pilot.py` | Runs everything on one September night to prove it works | About a dollar, capped |
| `compare_benchmarks.py` | Compares two daytime quote sources on the pilot day | Cents, capped |
| `tests/` | 73 checks on made-up data with known answers | No |

## One-time setup (Mac)

Open Terminal in this folder, then:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Put your Databento key in your shell profile so it never appears in code:

```bash
echo 'export DATABENTO_API_KEY="paste-your-key-here"' >> ~/.zshrc
source ~/.zshrc
```

Never commit the key. If it is ever pushed to GitHub, revoke it in the
Databento portal and create a new one.

Each time you open a new Terminal window, run `cd` into this folder and
`source .venv/bin/activate` first.

## Before registration

```bash
python -m pytest -q                    # logic checks, free
python select_symbols.py --download    # freeze the symbol lists (done November 21, 2026)
python quote_cost.py                   # price the study, free
python pilot.py                        # price the one-night pilot, free
python pilot.py --buy                  # buy one September night and run every measure
```

The pilot uses the evening of September 22, 2026. September is the selection
window, which the plan keeps out of every test.

## Registering

1. Commit this code and the public files in `selection/`. Note the commit hash.
2. Register the plan on OSF with the hash and the symbol lists.
3. Create `REGISTERED.txt` here containing the registration link and date,
   and commit it. The scripts refuse to touch study-window data without it.

## After the post-launch window closes (March 2027)

```bash
python build_panel.py --window pre          # shows the price
python build_panel.py --window pre --buy
python build_panel.py --window post --buy
python earnings_dates.py --email you@example.com   # earnings nights, from SEC filings
python analyze.py                           # primary results and checks
```

`earnings_dates.py` reads public filing times only and is free. It prints any
stock with no earnings filing in the range. Those are usually foreign
companies that report on Form 6-K: add their release times to
`earnings_manual.csv` and run it again.

Only after the primary results are written up:

```bash
python build_panel.py --window confirm --buy
python analyze.py --confirmation
```

Every download prints its price first and refuses to run above `--max-cost`.

## Files you maintain by hand in `selection/`

| File | Columns | Purpose |
| --- | --- | --- |
| `overrides.csv` | symbol, security_class, reason | Corrections to the directory's security type |
| `corporate_actions.csv` | symbol, trade_date, reason | Split dates; return measures are dropped on these stock-days |
| `earnings_manual.csv` | symbol, released_et, link | Release times for companies with no Form 8-K, written like `2026-11-04 16:05` (Eastern) |

`earnings_dates.csv` is written by `earnings_dates.py`; do not edit it by hand.
Symbols use the dot style (`BRK.B`) in the last two files.

## What to commit

Commit the code and these files in `selection/`:

| File | What it is |
| --- | --- |
| `registered_symbols.csv` | The 100 stocks and 20 ETFs with their ranks and September 2026 overnight dollar volume. The study reads this file. |
| `overrides.csv` | The hand corrections to security type, with reasons |
| `selection_meta.json` | When and how the lists were built, with SHA-256 hashes of the list files |

Dollar volumes in `registered_symbols.csv` are computed from Blue Ocean ATS
data. Source: Databento, Blue Ocean ATS (OCEA.MEMOIR). They are published as
a one-time static list with Databento's permission, given by email on
November 29, 2026.

`stocks_100.csv`, `etfs_20.csv` and `ranked_all.csv` stay out of git: they
also carry prices from a second feed and the ranking of every other symbol,
which that permission does not cover. Their hashes are in
`selection_meta.json`. If the lists are ever rebuilt, run
`python select_symbols.py --registered-only` to refresh the public file.

The `data/` and `results/` folders are ignored by git: `data/` holds
purchased market data, which the licence does not allow republishing, and
`results/` is built from it. Check the licence before publishing any
results file.

## Rules the code follows

- Selection uses only sessions starting September 1 to 30, 2026.
- A session is dropped when its trade date is a market holiday, an early
  close, or the trading day before or after one. That leaves 41 pre-launch
  and 33 post-launch sessions.
- Quotes are one-second snapshots carried forward until the next change. A
  snapshot counts only with a bid, an ask above the bid, and a spread of at
  most 5% of the midpoint.
- A stock-night enters the spread test only if valid quotes cover at least
  25% of the 9:00 p.m. to 4:00 a.m. session.
- Boundary prices are the last valid midpoint in the prior five minutes,
  else the last trade (overnight) or one-minute bar close (regular hours) in
  the prior 30 minutes, else the stock-day is dropped.
- Standard errors are clustered by stock and by date; p-values use a t
  distribution with one fewer degrees of freedom than the smaller cluster count.
