"""Exploratory whole-account policies on frozen walk-forward predictions."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.compare_signal_strategies import simulate
from scripts.report_fixed_class2_history import DESTINATION as CLASS2
from scripts.report_fixed_long_history import CALENDAR
from scripts.report_nested_walk_forward import TERMINAL, SPY_RUN, load_spy, verify_report_inputs, xirr
from scripts.run_nested_walk_forward import OUTPUT, load_inputs, sha


OUT = OUTPUT.parent / "portfolio-policies-1962-2020-v1"
KEYS = ["panel", "horizon", "internal_start", "recipe"]
POLICIES = ["exit", "half", "confirmed"]
START = pd.Timestamp("1995-01-31")


def trend(close, dates):
    """Price below the trailing ten month-end closes including the decision close."""
    price = close.resample("ME").last()
    avg = price.rolling(10).mean()
    assert avg.loc[dates].notna().all() and (dates[-1] <= close.index[-1])
    return price.loc[dates].lt(avg.loc[dates]).to_numpy()


def signals():
    """Re-use natural alerts for fixed identities and the stored annual model choices."""
    rank = pd.read_csv(CLASS2 / "ranking.csv").query("signal_rule == 'natural'").reset_index(drop=True)
    assert len(rank) == 3116 and not rank.duplicated(KEYS + ["candidate"]).any()
    fixed = np.zeros((len(CALENDAR), len(rank)), bool)
    for (panel, h, start, recipe), group in rank.groupby(KEYS):
        path = CLASS2 / f"{panel}_h{h}_{start}_{recipe}_natural_actions.npz"
        with np.load(path) as old:
            np.testing.assert_array_equal(old["dates"], CALENDAR.to_numpy())
            np.testing.assert_array_equal(old["candidates"], group.candidate)
            assert not old["alerts"][CALENDAR.year < start].any()
            np.testing.assert_array_equal(old["alerts"].sum(axis=0), group.own_alerts)
            fixed[:, group.index] = old["alerts"]
    meta = rank[KEYS + ["candidate", "model", "features", "oversampling", "params"]].copy()
    meta["universe"] = "fixed"
    annual = pd.read_csv(OUTPUT / "outer_signals.csv.gz", parse_dates=["date"], date_format="mixed")
    annual = annual.loc[annual.strategy.isin(["annual_all", "annual_single"]) & (annual.date <= CALENDAR[-1])]
    rows, masks = [], []
    for key, group in annual.groupby(KEYS + ["strategy"]):
        group = group.sort_values("date")
        assert pd.DatetimeIndex(group.date).equals(CALENDAR[CALENDAR >= START])
        assert group.p0.between(0, 1).all()
        rows.append(dict(zip(KEYS + ["candidate"], key), universe="annual"))
        masks.append(((group.p0 > .5) & ~group.fallback).to_numpy())
    assert len(rows) == 28
    annual_mask = np.zeros((len(CALENDAR), len(rows)), bool)
    annual_mask[CALENDAR >= START] = np.array(masks).T
    return (pd.concat([meta, pd.DataFrame(rows)], ignore_index=True),
            np.column_stack([fixed, annual_mask]), rank)


def exposures(meta, flags, down):
    assert flags.shape == (len(down), len(meta))
    blocks = [pd.DataFrame({"universe": ["control", "control"],
                            "candidate": ["DCA", "MA10"], "policy": ["DCA", "MA10"]})]
    weights = [np.ones((len(down), 1)), (~down)[:, None]]
    for policy in POLICIES:
        blocks.append(meta.assign(policy=policy))
        active = flags & down[:, None] if policy == "confirmed" else flags
        weights.append(1.0 - active * (.5 if policy == "half" else 1.0))
    table = pd.concat(blocks, ignore_index=True)
    table.index.name = "id"
    return table, np.column_stack(weights)


def run_grid(weights, dates, close, fee_bps=0, terminal=TERMINAL, risk=False):
    """Vectorised monthly version of simulate(rebalance_scaled), including last re-entry."""
    assert len(dates) == len(weights) and dates.is_monotonic_increasing and dates.is_unique
    assert 0 <= fee_bps < 10000 and weights.min() >= 0 and weights.max() <= 1
    schedule = dates.append(pd.DatetimeIndex([dates[-1] + pd.offsets.MonthEnd(1)]))
    sessions = close.index[close.index.searchsorted(schedule, side="right")]
    assert (sessions > schedule).all() and sessions.is_unique and sessions[-2] <= terminal
    n = weights.shape[1]
    cash, stock, cost = np.zeros(n), np.zeros(n), np.zeros(n)
    fee = fee_bps / 10000
    previous = sessions[0]
    for i, date in enumerate(sessions):
        if date > terminal:
            break
        stock *= close.at[date] / close.at[previous]
        cash += 100. if i < len(dates) else 0.
        weight = weights[i] if i < len(dates) else 1.
        trade = weight * (cash + stock) - stock
        trade /= 1 + np.sign(trade) * weight * fee
        fees = abs(trade) * fee
        stock += trade
        cash -= trade + fees
        cost += fees
        assert cash.min() > -1e-6 and stock.min() > -1e-6
        previous = date
    wealth = stock * (close.at[terminal] / close.at[previous]) + cash
    dca = 100 * (close.at[terminal] / close.loc[sessions[:-1]]).sum() / (1 + fee)
    result = pd.DataFrame(dict(wealth=wealth, roi_pct=wealth / len(dates) - 100,
                               delta_roi_pp=(wealth - dca) / len(dates), fees=cost))
    result.loc[result.delta_roi_pp.abs() < 1e-8, "delta_roi_pp"] = 0.
    if risk:
        result["xirr_pct"] = [xirr(v, sessions[:-1], terminal) for v in wealth]
        result["delta_xirr_pp"] = result.xirr_pct - xirr(dca, sessions[:-1], terminal)
        result["alert_months"] = (weights < 1).sum(axis=0)
        result["episodes"] = (weights[0] < 1).astype(int) + ((weights[1:] < 1) & (weights[:-1] == 1)).sum(axis=0)
    return result


def freeze(table, weights, close):
    # Late-December signal executes in January, so November is the last used signal.
    train = (CALENDAR.year >= 1982) & (CALENDAR < "1994-12-01")
    terminal = close.loc[:"1994"].index[-1]
    assert terminal < START
    fixed = table.universe.eq("fixed")
    eligible = fixed | table.policy.eq("DCA")
    history = run_grid(weights[train][:, eligible], CALENDAR[train], close, 10, terminal)
    history.index = table.index[eligible]
    selection = []
    for policy in POLICIES:
        subset = history.loc[table.index[fixed & table.policy.eq(policy)]]
        # Stable order for exact ties; choose DCA for no positive internal gain.
        best = subset.wealth.max()
        winner = int(subset.index[subset.wealth >= best - 1e-6][0]) if best > history.at[0, "wealth"] + 1e-6 else 0
        selection.append(dict(policy=policy, id=winner, asof=terminal,
                              historical_roi_pct=history.at[winner, "roi_pct"],
                              dca_roi_pct=history.at[0, "roi_pct"]))
    return pd.DataFrame(selection)


def episode_check(weight, dates, prices, fee_bps, base_roi):
    """Re-run without each contiguous period of reduced exposure, deposits unchanged."""
    starts = np.where((weight < 1) & np.r_[True, weight[:-1] == 1])[0]
    stops = np.where((weight < 1) & np.r_[weight[1:] == 1, True])[0] + 1
    if not len(starts):
        return []
    assert len(starts) == len(stops)
    alternatives = np.tile(weight[:, None], (1, len(starts)))
    for j, (first, last) in enumerate(zip(starts, stops)):
        alternatives[first:last, j] = 1.
    result = run_grid(alternatives, dates, prices, fee_bps)
    schedule = dates.append(pd.DatetimeIndex([dates[-1] + pd.offsets.MonthEnd(1)]))
    sessions = prices.index[prices.index.searchsorted(schedule, side="right")]
    return [dict(signal=dates[a], sale=sessions[a], reentry=sessions[b], months=b-a,
                 exposure=weight[a], return_during_pct=100*(prices.at[sessions[b]]/prices.at[sessions[a]]-1),
                 delta_without_pp=result.at[j, "delta_roi_pp"],
                 effect_pp=base_roi-result.at[j, "roi_pct"])
            for j, (a, b) in enumerate(zip(starts, stops))]


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    verify_report_inputs(OUTPUT)
    assert json.loads((CLASS2 / "manifest.json").read_text())["source_manifest_sha256"] == sha(OUTPUT / "manifest.json")
    close, _ = load_inputs()
    spy = load_spy()
    assert spy is not None and spy.loc["1995":].index.equals(close.loc["1995":TERMINAL].index)
    meta, alerts, prior = signals()
    down = trend(close, CALENDAR)
    table, weights = exposures(meta, alerts, down)
    selected = freeze(table, weights, close)
    selected.to_csv(OUT / "frozen.csv", index=False)
    print("Fixed as of 1994", selected.to_string(index=False), flush=True)
    # Controls, common calendar, adjusted-ETF and episode sensitivities.
    cases = [
        ("price62", 1962, close, 0, None), ("cost62", 1962, close, 10, None),
        ("price82", 1982, close, 0, None), ("price95", 1995, close, 0, None),
        ("spy95", 1995, spy, 0, None), ("net95", 1995, spy, 10, None),
        ("high95", 1995, spy, 25, None), ("net05", 2005, spy, 10, None),
        ("net09", 2009, spy, 10, None),
        ("neutral00", 1995, spy, 10, (1998, 2002)),
        ("neutral08", 1995, spy, 10, (2005, 2008)),
    ]
    scores = {}
    for key, start, prices, cost, neutral in cases:
        window = CALENDAR.year >= start
        dates = CALENDAR[window]
        w = weights[window]
        if neutral:
            w[(dates.year >= neutral[0]) & (dates.year <= neutral[1])] = 1.
        grid = run_grid(w, dates, prices, cost, risk=key in ("price62", "net95"))
        assert grid.at[0, "delta_roi_pp"] == 0
        scores[key] = grid
        print(key, grid.iloc[:2].round(4).to_string(index=False), flush=True)
    np.testing.assert_allclose(scores["price62"].at[0, "wealth"], (prior.wealth - prior.delta_wealth), atol=1e-6)
    table["frozen"] = table.index.isin(selected.id)
    for key, grid in scores.items():
        cols = grid.columns if key in ("price62", "net95") else ["delta_roi_pp"]
        table = table.join(grid[cols].add_prefix(key + "_"))
    fixed = table.universe.eq("fixed")
    annual = table.universe.eq("annual")
    # Annual choices exist only from 1995. Never rank their pre-1995 DCA warmup.
    table.loc[annual, table.columns.str.startswith(("price62_", "price82_", "cost62_"))] = np.nan
    review = {0, 1, *selected.id}
    for _, group in table.loc[fixed].groupby("policy"):
        review.add(group.price62_wealth.idxmax())
        review.add(group.net95_wealth.idxmax())
    review.update(table.loc[annual].groupby("policy").net95_wealth.idxmax())
    review.update(table.index[annual & table.net95_delta_roi_pp.gt(0)])
    checks, ledgers, episodes = [], [], []
    for key, year, prices, fee, _ in [cases[0], cases[5]]:
        window = CALENDAR.year >= year
        for idx in sorted(review):
            if year == 1962 and annual[idx]:
                continue
            frame = pd.DataFrame(dict(exposure=weights[window, idx]), index=CALENDAR[window])
            stats, ledger = simulate(frame, prices, "rebalance_scaled", TERMINAL, fee_bps=fee)
            for column in ("wealth", "fees", "roi_pct", "xirr_pct"):
                np.testing.assert_allclose(stats[column], scores[key].at[idx, column], atol=1e-6, rtol=1e-10)
            assert stats["contributed"] == 100 * len(frame)
            checks.append(dict(id=idx, case=key, **stats))
            for row in episode_check(weights[window, idx], frame.index, prices, fee, stats["roi_pct"]):
                episodes.append(dict(id=idx, case=key, **row))
            annual_rows = ledger.groupby(ledger.index.year).tail(1)[["wealth", "contributed", "fees", "drawdown_pct"]]
            ledgers.append(annual_rows.assign(id=idx, case=key))
    table.to_csv(OUT / "ranking.csv")
    pd.DataFrame(checks).to_csv(OUT / "audit.csv", index=False)
    pd.DataFrame(episodes).to_csv(OUT / "episodes.csv", index=False)
    pd.concat(ledgers).to_csv(OUT / "curves.csv", index_label="date")
    pd.DataFrame(weights[:, sorted(review)], columns=sorted(review), index=CALENDAR).to_csv(OUT / "exposures.csv", index_label="date")
    files = [OUTPUT / "manifest.json", OUTPUT / "outer_signals.csv.gz", CLASS2 / "ranking.csv",
             CLASS2 / "manifest.json", *CLASS2.glob("*natural_actions.npz"), SPY_RUN / "inputs/spy_adjusted.csv",
             Path(__file__), Path(__file__).with_name("compare_signal_strategies.py")]
    (OUT / "manifest.json").write_text(json.dumps(dict(
        source_sha256={str(p):sha(p) for p in files}, contribution=100, terminal=str(TERMINAL),
        cases=[(k, y, "SPY" if p is spy else "GSPC", f, n) for k,y,p,f,n in cases],
        rule="P0 > 0.5. Exit entirely, cut equity to 50%, or exit if also below MA10. Re-enter on next favorable decision. DCA prior to signals. No interest or taxes. One final reset to 100% in February 2021.",
        freeze="Highest wealth per policy at end 1994, net 10 bp on trades, Jan 1982-Nov 1994 contributions, DCA if no gain. Stable order resolves ties.",
        evaluation="Exploratory on previously inspected data. Selectors retain prior annual members and fallback, with new investment rules. Annual predictors start 1995."), indent=2), encoding="utf-8")
    print("Records", len(table), "Independently checked", len(checks))


if __name__ == "__main__":
    main()
