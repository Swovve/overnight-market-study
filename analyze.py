"""Run the pre-registered tests on the stock-night panels.

Reads results/panel_pre.csv and results/panel_post.csv, writes
results/results.json and results/report.md.

Usage
-----
    python analyze.py                  # primary tests and the pre-specified checks
    python analyze.py --confirmation   # also run the sealed confirmation window

Every threshold below is copied from the pre-registration. Changing one after
registration requires a logged amendment.
"""

from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import requests

import stats
import study_data as sd

ALPHA = 0.05
H1_MIN_EFFECT = float(np.log(0.90))   # relative spread at least 10% lower
H2_MIN_EFFECT = 0.01                  # overnight share up at least 1 percentage point
H3_MIN_EFFECT = 0.10                  # reversal slope at least 0.10 closer to zero
MIN_DAYS_PER_PERIOD = 10              # a stock needs this many valid days in each period for H2
PLACEBO_SPLIT = date(2026, 11, 1)     # fake launch evening inside the pre-launch window
DOSE_CUT = 50                         # ranks 1-50 against 51-100
VIX_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS"
REF_DIR = sd.ROOT / "data" / "reference"
EARNINGS_FILE = sd.LIST_DIR / "earnings_dates.csv"
CORPORATE_ACTIONS_FILE = sd.LIST_DIR / "corporate_actions.csv"   # symbol,trade_date,reason
LARGE_MOVE = 0.40                     # 24-hour log returns beyond this are listed for review
RETURN_COLUMNS = ["r_24h", "r_on", "r_day"]


# --------------------------------------------------------------------- inputs

def load_vix() -> pd.Series:
    """Daily VIX close from FRED, cached locally."""
    path = REF_DIR / "VIXCLS.csv"
    if not path.exists():
        REF_DIR.mkdir(parents=True, exist_ok=True)
        response = requests.get(VIX_URL, timeout=60)
        response.raise_for_status()
        path.write_bytes(response.content)
    raw = pd.read_csv(path)
    raw.columns = ["date", "vix"]
    raw["vix"] = pd.to_numeric(raw["vix"], errors="coerce")
    raw["date"] = pd.to_datetime(raw["date"]).dt.date
    return raw.dropna().set_index("date")["vix"]


def add_controls(panel: pd.DataFrame, vix: pd.Series) -> pd.DataFrame:
    """Prior trading day's VIX close for each stock-night."""
    out = panel.copy()
    trade_dates = pd.to_datetime(out["trade_date"]).dt.date
    prev = trade_dates.map(sd.previous_trading_day)
    out["vix_prev"] = prev.map(vix).astype(float)
    return out


def drop_corporate_action_days(panel: pd.DataFrame, actions: pd.DataFrame | None) -> pd.DataFrame:
    """Blank the return measures on split and other price-adjusting dates.

    A split makes the close-to-close return meaningless, so those stock-days
    leave H2 and H3. Spread measures are kept.
    """
    out = panel.copy()
    out["corporate_action"] = False
    if actions is None or actions.empty:
        return out
    keys = set(zip(actions["symbol"].astype(str), actions["trade_date"].astype(str)))
    hit = [(sym, day) in keys for sym, day in zip(out["symbol"].astype(str), out["trade_date"].astype(str))]
    out.loc[hit, RETURN_COLUMNS] = np.nan
    out["corporate_action"] = hit
    return out


def load_corporate_actions() -> pd.DataFrame | None:
    return pd.read_csv(CORPORATE_ACTIONS_FILE, dtype=str) if CORPORATE_ACTIONS_FILE.exists() else None


def stock_dummies(symbols: pd.Series) -> tuple[np.ndarray, list[str]]:
    dummies = pd.get_dummies(symbols.astype(str), dtype=float)
    return dummies.to_numpy(), [f"fe_{c}" for c in dummies.columns]


# ---------------------------------------------------------------------- tests

def test_h1(panel: pd.DataFrame, outcome: str = "rel_spread", post_col: str = "post",
            dose: bool = False) -> dict:
    """Relative spread on a post-launch indicator, stock fixed effects, two controls."""
    cols = [outcome, post_col, "vix_prev", "rv_prev", "symbol", "trade_date"]
    d = panel.dropna(subset=[outcome, "vix_prev", "rv_prev"])[cols + (["rank"] if dose else [])]
    if d[post_col].nunique() < 2 or len(d) < 30:
        return {"error": "not enough data in both periods", "n": int(len(d))}
    fe, fe_names = stock_dummies(d["symbol"])
    regressors = [d[post_col].to_numpy(float), d["vix_prev"].to_numpy(float), d["rv_prev"].to_numpy(float)]
    names = ["post", "vix_prev", "rv_prev"]
    if dose:
        regressors.append((d[post_col] * (d["rank"] <= DOSE_CUT)).to_numpy(float))
        names.append("post_x_top50")
    X = np.column_stack(regressors + [fe])
    fit = stats.ols_cluster(d[outcome].to_numpy(float), X, names + fe_names,
                            [d["symbol"].to_numpy(), d["trade_date"].to_numpy()])
    key = "post_x_top50" if dose else "post"
    term = fit["terms"][key]
    return {"n": fit["n"], "stocks": int(d["symbol"].nunique()), "dof": fit["dof"], **term,
            "percent_change": float(np.expm1(term["coef"]) * 100),
            "post_coef": fit["terms"]["post"]["coef"]}


def weighted_price_contribution(d: pd.DataFrame) -> float:
    """Share of 24-hour price change set overnight: sum(sign(r24) * r_on) / sum(|r24|)."""
    d = d[np.isfinite(d["r_24h"]) & np.isfinite(d["r_on"]) & (d["r_24h"] != 0)]
    if len(d) < MIN_DAYS_PER_PERIOD:
        return np.nan
    return float((np.sign(d["r_24h"]) * d["r_on"]).sum() / d["r_24h"].abs().sum())


def test_h2(panel: pd.DataFrame, post_col: str = "post") -> dict:
    """Per-stock overnight share of price discovery, post minus pre, paired across stocks."""
    wpc = panel.groupby(["symbol", post_col]).apply(weighted_price_contribution, include_groups=False).unstack(post_col)
    if 0 not in wpc.columns or 1 not in wpc.columns:
        return {"error": "need both periods", "n": 0}
    wpc = wpc.dropna(subset=[0, 1])
    diff = (wpc[1] - wpc[0]).to_numpy()
    out = stats.paired_t(diff)
    boot = stats.bootstrap_mean_ci(diff)
    out.update(coef=out["mean"], pre_mean=float(wpc[0].mean()) if len(wpc) else np.nan,
               post_mean=float(wpc[1].mean()) if len(wpc) else np.nan,
               boot_ci_low=boot["ci_low"], boot_ci_high=boot["ci_high"], stocks=int(len(wpc)))
    return out


def test_h3(panel: pd.DataFrame, post_col: str = "post") -> dict:
    """Day return on overnight return, with the slope allowed to change after launch."""
    d = panel.dropna(subset=["r_day", "r_on"])
    if d[post_col].nunique() < 2 or len(d) < 30:
        return {"error": "not enough data in both periods", "n": int(len(d))}
    fe, fe_names = stock_dummies(d["symbol"])
    post = d[post_col].to_numpy(float)
    r_on = d["r_on"].to_numpy(float)
    X = np.column_stack([r_on, r_on * post, post, fe])
    fit = stats.ols_cluster(d["r_day"].to_numpy(float), X, ["r_on", "r_on_x_post", "post"] + fe_names,
                            [d["symbol"].to_numpy(), d["trade_date"].to_numpy()])
    term = fit["terms"]["r_on_x_post"]
    return {"n": fit["n"], "stocks": int(d["symbol"].nunique()), "dof": fit["dof"], **term,
            "pre_slope": fit["terms"]["r_on"]["coef"],
            "post_slope": fit["terms"]["r_on"]["coef"] + term["coef"]}


def test_untreated_hour(panel: pd.DataFrame) -> dict:
    """C1: on Blue Ocean, did the 9 p.m.-4 a.m. spread improve more than the 8-9 p.m. spread?"""
    keep = ["symbol", "trade_date", "post", "vix_prev", "rv_prev"]
    treated = panel[keep + ["rel_spread_boats"]].rename(columns={"rel_spread_boats": "y"}).assign(treated=1.0)
    control = panel[keep + ["rel_spread_8pm_boats"]].rename(columns={"rel_spread_8pm_boats": "y"}).assign(treated=0.0)
    d = pd.concat([treated, control], ignore_index=True).dropna(subset=["y", "vix_prev", "rv_prev"])
    if d["post"].nunique() < 2 or d["treated"].nunique() < 2:
        return {"error": "not enough data", "n": int(len(d))}
    fe, fe_names = stock_dummies(d["symbol"])
    post, tr = d["post"].to_numpy(float), d["treated"].to_numpy(float)
    X = np.column_stack([post, tr, post * tr, d["vix_prev"].to_numpy(float), d["rv_prev"].to_numpy(float), fe])
    fit = stats.ols_cluster(d["y"].to_numpy(float), X,
                            ["post", "treated", "post_x_treated", "vix_prev", "rv_prev"] + fe_names,
                            [d["symbol"].to_numpy(), d["trade_date"].to_numpy()])
    return {"n": fit["n"], **fit["terms"]["post_x_treated"]}


# ------------------------------------------------------------------- verdicts

def verdict(coef: float, p_adjusted: float, expected_sign: int, min_effect: float) -> str:
    """confirmed / contradicted / not confirmed, per the pre-registration."""
    if not (np.isfinite(coef) and np.isfinite(p_adjusted)):
        return "not testable"
    significant = p_adjusted < ALPHA
    if significant and np.sign(coef) == expected_sign and abs(coef) >= abs(min_effect):
        return "confirmed"
    if significant and np.sign(coef) == -expected_sign:
        return "contradicted"
    return "not confirmed"


def run_family(panel: pd.DataFrame, post_col: str = "post") -> dict:
    """H1, H2 and H3 with Holm-adjusted p-values and verdicts."""
    h1, h2, h3 = test_h1(panel, post_col=post_col), test_h2(panel, post_col), test_h3(panel, post_col)
    adjusted = stats.holm({name: res.get("p", np.nan) for name, res in (("H1", h1), ("H2", h2), ("H3", h3))})
    rules = {"H1": (-1, H1_MIN_EFFECT), "H2": (+1, H2_MIN_EFFECT), "H3": (+1, H3_MIN_EFFECT)}
    out = {}
    for name, res in (("H1", h1), ("H2", h2), ("H3", h3)):
        sign, effect = rules[name]
        res["p_holm"] = adjusted[name]
        res["verdict"] = verdict(res.get("coef", np.nan), adjusted[name], sign, effect)
        out[name] = res
    # H3 asks whether reversal shrank. With no reversal before launch (a pre-launch
    # slope at or above zero) there is nothing to shrink, so the test has no reading.
    pre_slope = h3.get("pre_slope", np.nan)
    if np.isfinite(pre_slope) and pre_slope >= 0:
        h3["verdict"] = "not testable"
        h3["note"] = "pre-launch slope is not negative, so there is no reversal to reduce"
    return out


def run_all(pre: pd.DataFrame, post: pd.DataFrame, confirm: pd.DataFrame | None, vix: pd.Series,
            actions: pd.DataFrame | None = None) -> dict:
    both = drop_corporate_action_days(add_controls(pd.concat([pre, post], ignore_index=True), vix), actions)
    stocks = both[both["group"] == "stock"]
    etfs = both[both["group"] == "etf"]
    results = {"primary": run_family(stocks), "checks": {}}
    checks = results["checks"]

    pre_only = stocks[stocks["post"] == 0].copy()
    pre_only["placebo_post"] = (pd.to_datetime(pre_only["evening"]).dt.date >= PLACEBO_SPLIT).astype(int)
    checks["placebo_launch"] = run_family(pre_only, post_col="placebo_post")
    checks["untreated_hour"] = test_untreated_hour(stocks)
    checks["venue_held_fixed"] = test_h1(stocks, outcome="rel_spread_boats")
    checks["dose_top50_vs_rest"] = test_h1(stocks, dose=True)
    checks["etfs"] = run_family(etfs)

    if EARNINGS_FILE.exists():
        earnings = pd.read_csv(EARNINGS_FILE, dtype=str)
        keys = set(zip(earnings["symbol"], earnings["trade_date"]))
        mask = [(s, t) not in keys for s, t in zip(stocks["symbol"], stocks["trade_date"])]
        checks["earnings_nights_excluded"] = run_family(stocks[mask])
    else:
        checks["earnings_nights_excluded"] = {"skipped": f"{EARNINGS_FILE.name} not found"}

    if confirm is not None:
        sealed = add_controls(pd.concat([pre, confirm.assign(post=1)], ignore_index=True), vix)
        sealed = drop_corporate_action_days(sealed, actions)
        checks["confirmation_window"] = run_family(sealed[sealed["group"] == "stock"])

    results["descriptive"] = describe(stocks)
    return results


def describe(stocks: pd.DataFrame) -> dict:
    """Untested description: volume shares, quote coverage, how boundary prices were sourced."""
    out = {}
    for label, part in (("pre", stocks[stocks["post"] == 0]), ("post", stocks[stocks["post"] == 1])):
        volume_share = part["volume_on"].sum() / (part["volume_on"].sum() + part["volume_reg"].sum())
        out[label] = {
            "stock_nights": int(len(part)),
            "nights_passing_coverage_rule": int(part["rel_spread"].notna().sum()),
            "median_quoted_spread_bps": float(part["qs_on"].median()),
            "median_coverage": float(part["cov_on"].median()),
            "median_effective_spread_bps": float(part["eff_on"].median()),
            "median_per_trade_effective_spread_bps": float(part["eff_on_median"].median()),
            "overnight_share_of_volume": float(volume_share) if np.isfinite(volume_share) else None,
            "boundary_prices_from_fallback": int((part[["src_21", "src_04", "src_close"]] == "print").sum().sum()),
            "stock_days_dropped_no_price": int(part[["r_24h", "r_on"]].isna().any(axis=1).sum()),
            "corporate_action_days_removed": int(part["corporate_action"].sum()),
            "large_moves_to_review": [
                f"{r.symbol} {r.trade_date} {r.r_24h:+.2f}"
                for r in part[part["r_24h"].abs() > LARGE_MOVE].itertuples()
            ],
        }
    return out


# --------------------------------------------------------------------- output

def format_report(results: dict) -> str:
    lines = ["# Results", "", f"Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC.", "",
             "## Primary hypotheses", "",
             "| | Estimate | 95% CI | p | Holm p | n | Verdict |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for name, r in results["primary"].items():
        if "error" in r:
            lines.append(f"| {name} | {r['error']} | | | | {r.get('n', 0)} | {r['verdict']} |")
            continue
        lines.append(f"| {name} | {r['coef']:.4f} | {r['ci_low']:.4f} to {r['ci_high']:.4f} | "
                     f"{r['p']:.4f} | {r['p_holm']:.4f} | {r['n']} | {r['verdict']} |")
    lines += ["", "H1 estimate is the change in log relative spread. H2 is the change in the overnight",
              "share of price discovery. H3 is the change in the reversal slope.", "",
              "## Pre-specified checks", "", "```json", json.dumps(results["checks"], indent=2, default=str), "```",
              "", "## Description (not tested)", "", "```json",
              json.dumps(results["descriptive"], indent=2, default=str), "```", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--confirmation", action="store_true", help="include the sealed confirmation window")
    args = parser.parse_args()

    sd.require_registration("post")
    pre = pd.read_csv(sd.RESULTS_DIR / "panel_pre.csv")
    post = pd.read_csv(sd.RESULTS_DIR / "panel_post.csv")
    confirm = None
    if args.confirmation:
        if not (sd.RESULTS_DIR / "results.json").exists():
            raise SystemExit("Write up the primary results first: run without --confirmation.")
        confirm = pd.read_csv(sd.RESULTS_DIR / "panel_confirm.csv")

    results = run_all(pre, post, confirm, load_vix(), load_corporate_actions())
    name = "results_with_confirmation" if args.confirmation else "results"
    (sd.RESULTS_DIR / f"{name}.json").write_text(json.dumps(results, indent=2, default=str))
    report = format_report(results)
    (sd.RESULTS_DIR / f"{name.replace('results', 'report')}.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
