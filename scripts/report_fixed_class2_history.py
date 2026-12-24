"""Evaluate the original 200/0 purchase rule on fixed, saved OOS candidates."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from models.src.walk_forward import mature_index
from scripts.compare_contribution_rules import simulate_amounts
from scripts.report_fixed_long_history import CALENDAR, COMMON_FORECAST_START, xirr_grid
from scripts.report_nested_walk_forward import TERMINAL, load_candidates, predictive, verify_report_inputs, xirr
from scripts.run_nested_walk_forward import HORIZONS, OUTPUT, load_inputs, sha


DESTINATION = OUTPUT.parent / "fixed-class2-1962-2020-v1"


def purchase_grid(alerts, close, cash_rate=0.0, fee_bps=0.0):
    """Equivalent to class_2_0/equal funding for a matrix of fixed candidates.

    Save 100 each included month. A favourable class requests 200, limited by
    accumulated cash. A bearish class requests zero. Positions are retained.
    """
    sessions = close.index[close.index.searchsorted(alerts.index, side="right")]
    assert (sessions <= TERMINAL).all() and sessions.is_unique
    prices = close.loc[sessions].to_numpy()
    cash = np.zeros(alerts.shape[1])
    shares = np.zeros(alerts.shape[1])
    purchases = np.empty(alerts.shape, dtype=float)
    previous = sessions[0]
    for i, (date, px, bearish) in enumerate(zip(sessions, prices, alerts.to_numpy(dtype=bool))):
        cash *= (1 + cash_rate) ** ((date - previous).days / 365.25)
        cash += 100
        budget = np.minimum(np.where(bearish, 0.0, 200.0), cash)
        purchases[i] = budget
        cash -= budget
        shares += budget / ((1 + fee_bps / 10000) * px)
        previous = date
    cash *= (1 + cash_rate) ** ((TERMINAL - previous).days / 365.25)
    return shares * close.loc[TERMINAL] + cash, cash, purchases, sessions


def daily_risk_grid(purchases, sessions, close):
    """Reconcile wealth and flow-adjusted drawdown on the full daily market calendar."""
    prices = close.loc[sessions[0]:TERMINAL]
    locations = prices.index.get_indexer(sessions)
    assert (locations >= 0).all()
    daily_buys = np.zeros((len(prices), purchases.shape[1]))
    daily_buys[locations] = purchases
    flows = np.zeros(len(prices))
    flows[locations] = 100
    cash = np.cumsum(flows[:, None] - daily_buys, axis=0).clip(min=0)
    shares = np.cumsum(daily_buys / prices.to_numpy()[:, None], axis=0)
    wealth = cash + shares * prices.to_numpy()[:, None]
    returns = np.vstack([np.ones(purchases.shape[1]), (wealth[1:] - flows[1:, None]) / wealth[:-1]])
    nav = np.cumprod(returns, axis=0)
    drawdown = nav / np.maximum.accumulate(nav, axis=0) - 1
    year_end = np.flatnonzero(np.r_[prices.index.year[1:] != prices.index.year[:-1], True])
    return wealth[-1], 100 * drawdown.min(axis=0), 100 * (cash / wealth).mean(axis=0), prices.index[year_end], wealth[year_end]


def comparison(alerts, close, *, fee_bps=0.0, cash_rate=0.0):
    wealth, cash, purchases, sessions = purchase_grid(alerts, close, cash_rate=cash_rate, fee_bps=fee_bps)
    baseline = (100 * close.loc[TERMINAL] / close.loc[sessions]).sum() / (1 + fee_bps / 10000)
    rates = xirr_grid(wealth, sessions)
    base_rate = xirr(baseline, sessions)
    return dict(wealth=wealth, terminal_cash=cash, xirr_pct=rates, delta_xirr_pp=rates-base_rate,
                delta_wealth=wealth-baseline, purchases=purchases, sessions=sessions,
                dca_wealth=baseline, dca_xirr_pct=base_rate)


def rank_class2(risk, signals, target, close, horizon, identities):
    alerts = signals.reindex(CALENDAR, fill_value=False).astype(bool)
    base = comparison(alerts, close)
    daily, dd, cash_pct, years, annual_wealth = daily_risk_grid(base["purchases"], base["sessions"], close)
    np.testing.assert_allclose(daily, base["wealth"], rtol=1e-11)
    # All supplementary portfolios use exactly the same binary signals, independently restarted.
    scenarios = {"fee10": comparison(alerts, close, fee_bps=10),
                 "fee25": comparison(alerts, close, fee_bps=25),
                 "cash2": comparison(alerts, close, cash_rate=0.02),
                 "exclude_1998_2002": comparison(alerts.loc[~alerts.index.year.isin(range(1998, 2003))], close),
                 "exclude_2005_2008": comparison(alerts.loc[~alerts.index.year.isin(range(2005, 2009))], close),
                 "start1982": comparison(alerts.loc["1982":], close),
                 "start1995": comparison(alerts.loc["1995":], close)}
    baseline = pd.Series(index=risk.index, dtype=float)
    for year in risk.index.year.unique():
        origin = pd.Timestamp(year, 1, 31)
        baseline.loc[str(year)] = target.loc[mature_index(target.index, horizon, origin)].eq(0).mean()
    pred = []
    for candidate in risk.columns:
        frame = pd.DataFrame(dict(actual=target.loc[risk.index], p0=risk[candidate], alert=signals[candidate], baseline_p0=baseline))
        stats = predictive(frame.loc[COMMON_FORECAST_START:])
        stats["AP0_own"] = average_precision_score(frame.actual.eq(0), frame.p0)
        stats["own_n"] = len(frame)
        stats["own_alerts"] = int(frame.alert.sum())
        stats["first_alert"] = frame.index[frame.alert][0] if frame.alert.any() else pd.NaT
        pred.append(dict(candidate=candidate, **stats))
    rank = pd.DataFrame(pred).set_index("candidate").loc[risk.columns]
    rank["first_prediction"] = risk.index[0]
    rank["pre_prediction_DCA_months"] = int((CALENDAR < risk.index[0]).sum())
    for name in ("wealth", "terminal_cash", "xirr_pct", "delta_xirr_pp", "delta_wealth"):
        rank[name] = base[name]
    rank["roi_pct"] = 100 * (base["wealth"] / (100 * len(CALENDAR)) - 1)
    rank["drawdown_pct"] = dd
    rank["mean_cash_pct"] = cash_pct
    rank["different_purchase_months"] = (base["purchases"] != 100).sum(axis=0)
    rank["double_purchase_months"] = (base["purchases"] > 100).sum(axis=0)
    for label, result in scenarios.items():
        rank[f"{label}_delta_xirr_pp"] = result["delta_xirr_pp"]
        if label.startswith("start"):
            rank[f"{label}_delta_wealth"] = result["delta_wealth"]
    rank["robust_positive"] = rank[["delta_xirr_pp", "fee10_delta_xirr_pp", "exclude_1998_2002_delta_xirr_pp", "exclude_2005_2008_delta_xirr_pp"]].gt(1e-9).all(axis=1)
    rank["rank_AP0"] = rank.AP0.rank(ascending=False, method="min").astype(int)
    rank["rank_XIRR"] = rank.xirr_pct.rank(ascending=False, method="min").astype(int)
    # Verify both extremes against the original contribution-rule implementation.
    for index in {int(np.argmax(base["wealth"])), int(np.argmin(base["wealth"]))}:
        requested = pd.Series(np.where(alerts.iloc[:, index], 0.0, 200.0), index=CALENDAR)
        verified, ledger = simulate_amounts(requested, close, TERMINAL, "equal")
        np.testing.assert_array_equal(ledger.purchase, base["purchases"][:, index])
        np.testing.assert_allclose(verified["wealth"], base["wealth"][index], atol=1e-6)
        np.testing.assert_allclose(verified["xirr_pct"], base["xirr_pct"][index], atol=1e-8)
        np.testing.assert_allclose(verified["max_drawdown_pct"], dd[index], atol=1e-8)
    return rank.rename_axis("candidate").reset_index().merge(identities, on="candidate", validate="one_to_one"), alerts, base["purchases"], years, annual_wealth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=OUTPUT)
    parser.add_argument("--out-dir", type=Path, default=DESTINATION)
    args = parser.parse_args()
    source, out = args.input.resolve(), args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest = verify_report_inputs(source)
    close, inputs = load_inputs()
    historical = Path(manifest["historical_path"])
    baseline_alerts = pd.DataFrame(False, index=CALENDAR, columns=["DCA"])
    baseline = comparison(baseline_alerts, close)
    baseline_check, _ = simulate_amounts(pd.Series(100.0, index=CALENDAR), close, TERMINAL, "equal")
    np.testing.assert_allclose(baseline["wealth"][0], baseline_check["wealth"], atol=1e-6)
    _, _, _, years, dca_wealth = daily_risk_grid(baseline["purchases"], baseline["sessions"], close)
    pd.Series(dca_wealth[:, 0], index=years, name="wealth").to_csv(out / "dca_annual.csv", index_label="date")
    cases = [("archive", 36, 1972, "full"), ("archive", 36, 1982, "full")]
    cases += [("hybrid", h, 1982, recipe) for h in HORIZONS for recipe in ("full", "legacy")]
    rankings, curves, audits = [], [], []
    for panel, h, start, recipe in cases:
        _, target = inputs[panel, h]
        risk, legacy, _, identities = load_candidates(source, historical, panel, h, recipe, target)
        risk = risk.loc[str(start):"2020"]
        cuts = [("natural", risk.gt(0.5))]
        if recipe == "legacy":
            cuts.append(("legacy_f1", legacy.loc[risk.index, risk.columns]))
        for signal_rule, signals in cuts:
            ranking, alerts, purchases, years, annual = rank_class2(risk, signals, target, close, h, identities)
            meta = dict(panel=panel, horizon=h, internal_start=start, recipe=recipe, signal_rule=signal_rule)
            rankings.append(ranking.assign(**meta))
            key = f"{panel}_h{h}_{start}_{recipe}_{signal_rule}"
            np.savez_compressed(out / f"{key}_actions.npz", dates=CALENDAR.to_numpy(), candidates=np.array(alerts.columns.tolist()), alerts=alerts.to_numpy(), purchases=purchases)
            curves.append(pd.DataFrame(annual.T, index=risk.columns, columns=years.strftime("%Y-%m-%d")).rename_axis("candidate").reset_index().assign(**meta))
            audits.append(dict(**meta, candidates=risk.shape[1], prediction_rows=risk.size, first_prediction=str(risk.index[0]), last_prediction=str(risk.index[-1])))
            print(f"Completed {key}: {len(ranking)} setups", flush=True)
    rank = pd.concat(rankings, ignore_index=True)
    assert len(rank) == 3116 + 1476 and not rank.duplicated(["panel", "horizon", "internal_start", "recipe", "signal_rule", "candidate"]).any()
    rank.to_csv(out / "ranking.csv", index=False)
    pd.concat(curves, ignore_index=True).to_csv(out / "annual_wealth.csv.gz", index=False)
    pd.DataFrame(audits).to_csv(out / "audit.csv", index=False)
    (out / "manifest.json").write_text(json.dumps({"source_manifest_sha256": sha(source / "manifest.json"),
        "start": str(CALENDAR[0]), "end": str(CALENDAR[-1]), "terminal": str(TERMINAL),
        "contribution":100, "contribution_count":len(CALENDAR), "DCA":baseline_check, "setups":3116,
        "comparisons":len(rank), "method":"Fixed candidate identities; 200/0 capped by cash reserves under equal 100/month saving; natural p0>0.5 for all and original purged-fold F1 for legacy; DCA before first OOS signal."},indent=2),encoding="utf-8")
    print(f"Verified {len(rank)} strategy comparisons; {out}", flush=True)


if __name__ == "__main__":
    main()
