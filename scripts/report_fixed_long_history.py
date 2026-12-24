"""Compare fixed candidate identities from 1962 using saved annual OOS scores."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from models.src.nested_walk_forward import economic_thresholds, sufficient_history
from models.src.walk_forward import mature_index
from scripts.compare_signal_strategies import simulate
from scripts.report_nested_walk_forward import (
    TERMINAL, economic_history, load_candidates, opportunities, predictive,
    verify_report_inputs, xirr,
)
from scripts.run_nested_walk_forward import HORIZONS, OUTPUT, load_inputs, sha


START = "1962-01-31"
END = "2020-12-31"
CALENDAR = pd.date_range(START, END, freq="ME")
COMMON_FORECAST_START = "1982-01-31"
DESTINATION = OUTPUT.parent / "fixed-1962-2020-v1"


def fixed_alerts(risk, original_alerts, target, close, horizon, recipe):
    """Keep the candidate identity fixed; only its historical alert cutoff is refit."""
    if recipe == "legacy":
        # F1 cutoffs were fitted to purged, mature training data in every original fold.
        return original_alerts.loc[risk.index, risk.columns].astype(bool), None
    alerts = pd.DataFrame(False, index=risk.index, columns=risk.columns)
    cutoffs = []
    for year in risk.index.year.unique():
        origin = pd.Timestamp(year, 1, 31)
        mature = risk.loc[mature_index(risk.index, horizon, origin)]
        actual = target.loc[mature.index]
        cuts = np.full(risk.shape[1], np.inf)
        if sufficient_history(actual):
            history, market = economic_history(mature, close, horizon, origin)
            assert (market.delayed_date < origin).all()
            cuts, _ = economic_thresholds(history, market.immediate, market.delayed)
            alerts.loc[str(year)] = risk.loc[str(year)].to_numpy() > cuts
        cutoffs.append(pd.Series(cuts, index=risk.columns, name=origin))
    return alerts, pd.DataFrame(cutoffs)


def wealth_grid(alerts, market):
    """Terminal value per candidate on the same contribution schedule."""
    assert alerts.index.equals(market.index)
    base = market.immediate.sum()
    delta = (market.delayed - market.immediate).to_numpy() @ alerts.to_numpy(dtype=float)
    return base + delta, base


def xirr_grid(wealth, dates, scale=1.0):
    return np.array([xirr(value * scale, dates) for value in wealth])


def daily_grid(alerts, market, close):
    """Vectorised version of the contribution-only daily ledger, with zero fees and cash rate."""
    prices = close.loc[market.immediate_date.iloc[0]:TERMINAL]
    immediate = prices.index.get_indexer(market.immediate_date)
    delayed = prices.index.get_indexer(market.delayed_date)
    assert (immediate >= 0).all() and (delayed >= 0).all()
    assert len(np.unique(immediate)) == len(immediate) and len(np.unique(delayed)) == len(delayed)
    active = alerts.to_numpy(dtype=bool)
    buys = np.zeros((len(prices), active.shape[1]), dtype=float)
    buys[immediate] += 100 * ~active
    buys[delayed] += 100 * active
    flow = np.zeros(len(prices))
    flow[immediate] = 100
    cash = np.cumsum(flow[:, None] - buys, axis=0)
    assert cash.min() >= -1e-8
    shares = np.cumsum(buys / prices.to_numpy()[:, None], axis=0)
    wealth = shares * prices.to_numpy()[:, None] + cash
    assert (wealth > 0).all()
    returns = np.vstack([wealth[0] / flow[0], (wealth[1:] - flow[1:, None]) / wealth[:-1]])
    nav = np.cumprod(returns, axis=0)
    drawdown = nav / np.maximum(np.maximum.accumulate(nav, axis=0), 1.0) - 1
    annual_ends = np.flatnonzero(np.r_[prices.index.year[1:] != prices.index.year[:-1], True])
    return wealth[-1], 100 * drawdown.min(axis=0), 100 * (cash / wealth).mean(axis=0), prices.index[annual_ends], wealth[annual_ends]


def evaluate_group(risk, original_alerts, target, close, horizon, recipe, identities):
    """Full investment calendar and common OOS predictive calendar, with separate warm-up."""
    risk = risk.loc[:END]
    actual = target.loc[risk.index]
    observed_alerts, cuts = fixed_alerts(risk, original_alerts, target, close, horizon, recipe)
    alerts = observed_alerts.reindex(CALENDAR, fill_value=False)
    market = opportunities(close, CALENDAR, horizon, TERMINAL)
    dates = pd.DatetimeIndex(market.immediate_date)
    wealth, base = wealth_grid(alerts, market)
    rates, dca_rate = xirr_grid(wealth, dates), xirr(base, dates)
    daily_wealth, drawdowns, cash_pct, years, annual_wealth = daily_grid(alerts, market, close)
    np.testing.assert_allclose(daily_wealth, wealth, rtol=1e-11)
    common_market = opportunities(close, CALENDAR, 36, TERMINAL)
    common_wealth, common_base = wealth_grid(alerts, common_market)
    common_delta = xirr_grid(common_wealth, dates) - xirr(common_base, dates)
    fee_delta = xirr_grid(wealth, dates, scale=1 / 1.001) - xirr(base / 1.001, dates)
    fee25_delta = xirr_grid(wealth, dates, scale=1 / 1.0025) - xirr(base / 1.0025, dates)
    # Cash interest accrues to the terminal date in the same manner as simulate().
    growth_in = 1.02 ** ((TERMINAL - dates).days.to_numpy() / 365.25)
    growth_out = 1.02 ** ((TERMINAL - pd.DatetimeIndex(market.delayed_date)).days.to_numpy() / 365.25)
    interest = 100 * (growth_in - growth_out) @ alerts.to_numpy(dtype=float)
    cash_delta = xirr_grid(wealth + interest, dates) - dca_rate
    exclusions = {}
    for low, high in [(1998, 2002), (2005, 2008)]:
        mask = ~CALENDAR.year.isin(range(low, high + 1))
        scenario_wealth, scenario_base = wealth_grid(alerts.loc[mask], market.loc[mask])
        exclusions[f"exclude_{low}_{high}_delta_xirr_pp"] = xirr_grid(scenario_wealth, dates[mask]) - xirr(scenario_base, dates[mask])
    gain = (market.delayed - market.immediate).to_numpy()[:, None] * alerts.to_numpy(dtype=float)
    # Positive/negative contribution cohorts, with every cohort valued on the same terminal date.
    blocks = pd.DataFrame(gain, index=CALENDAR).groupby((CALENDAR.year // 5) * 5).sum()
    positive = blocks.gt(1e-7).sum().to_numpy()
    negative = blocks.lt(-1e-7).sum().to_numpy()
    baseline = pd.Series(index=risk.index, dtype=float)
    for year in risk.index.year.unique():
        origin = pd.Timestamp(year, 1, 31)
        baseline.loc[str(year)] = target.loc[mature_index(target.index, horizon, origin)].eq(0).mean()
    pred = []
    for candidate in risk.columns:
        frame = pd.DataFrame(dict(actual=actual, p0=risk[candidate], alert=observed_alerts[candidate], baseline_p0=baseline))
        stats = predictive(frame.loc[COMMON_FORECAST_START:])
        stats["AP0_own"] = average_precision_score(actual.eq(0), frame.p0)
        stats["own_n"] = len(frame)
        stats["own_alerts"] = int(frame.alert.sum())
        stats["first_alert"] = frame.index[frame.alert][0] if frame.alert.any() else pd.NaT
        pred.append(dict(candidate=candidate, **stats))
    ranking = pd.DataFrame(pred).set_index("candidate").loc[risk.columns]
    ranking["first_prediction"] = risk.index[0]
    ranking["pre_prediction_DCA_months"] = int((CALENDAR < risk.index[0]).sum())
    ranking["wealth"] = wealth
    ranking["delta_wealth"] = wealth - base
    ranking["roi_pct"] = 100 * (wealth / (100 * len(CALENDAR)) - 1)
    ranking["xirr_pct"] = rates
    ranking["delta_xirr_pp"] = rates - dca_rate
    ranking["drawdown_pct"] = drawdowns
    ranking["mean_cash_pct"] = cash_pct
    ranking["fixed36_delta_xirr_pp"] = common_delta
    ranking["fee10_delta_xirr_pp"] = fee_delta
    ranking["fee25_delta_xirr_pp"] = fee25_delta
    ranking["cash2_delta_xirr_pp"] = cash_delta
    for name, result in exclusions.items():
        ranking[name] = result
    ranking["robust_positive"] = ranking[["delta_xirr_pp", "fee10_delta_xirr_pp", *exclusions]].gt(1e-9).all(axis=1)
    ranking["positive_blocks"] = positive
    ranking["negative_blocks"] = negative
    ranking["rank_AP0"] = ranking.AP0.rank(ascending=False, method="min").astype(int)
    ranking["rank_XIRR"] = ranking.xirr_pct.rank(ascending=False, method="min").astype(int)
    ranking = ranking.rename_axis("candidate").reset_index().merge(identities, on="candidate", validate="one_to_one")
    # Independently reconcile the grid's top economic setup to the project simulator.
    idx = int(np.argmax(wealth))
    check, _ = simulate(alerts.iloc[:, [idx]].rename(columns={alerts.columns[idx]: "alert"}), close, f"delay_{horizon}", TERMINAL)
    np.testing.assert_allclose(check["wealth"], wealth[idx], rtol=1e-11)
    np.testing.assert_allclose(check["xirr_pct"], rates[idx], atol=1e-8)
    np.testing.assert_allclose(check["max_drawdown_pct"], drawdowns[idx], atol=1e-8)
    return ranking, alerts, cuts, years, annual_wealth, blocks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=OUTPUT)
    parser.add_argument("--out-dir", type=Path, default=DESTINATION)
    args = parser.parse_args()
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    source = args.input.resolve()
    manifest = verify_report_inputs(source)
    historical = Path(manifest["historical_path"])
    close, inputs = load_inputs()
    baseline_frame = pd.DataFrame({"alert": False}, index=CALENDAR)
    baseline, dca_ledger = simulate(baseline_frame, close, "dca", TERMINAL)
    assert baseline["contributed"] == 70800
    dca_curve = dca_ledger.groupby(dca_ledger.index.year).tail(1).wealth
    dca_curve.to_csv(out / "dca_annual.csv", index_label="date")
    rankings, audit, curves, block_tables = [], [], [], []
    cases = [("archive", 36, 1972, "full"), ("archive", 36, 1982, "full")]
    cases += [("hybrid", h, 1982, recipe) for h in HORIZONS for recipe in ("full", "legacy")]
    for panel, h, start, recipe in cases:
        _, target = inputs[panel, h]
        risk, previous, _, identities = load_candidates(source, historical, panel, h, recipe, target)
        risk = risk.loc[str(start):END]
        result, alerts, cuts, years, annual_wealth, blocks = evaluate_group(risk, previous, target, close, h, recipe, identities)
        meta = dict(panel=panel, horizon=h, internal_start=start, recipe=recipe)
        rankings.append(result.assign(**meta))
        key = f"{panel}_h{h}_{start}_{recipe}"
        # The saved matrix contains the fixed rule's actions, with no future labels.
        np.savez_compressed(out / f"{key}_alerts.npz", dates=CALENDAR.to_numpy(), candidates=np.array(alerts.columns.tolist()), alerts=alerts.to_numpy())
        if cuts is not None:
            cuts.rename_axis("origin").to_csv(out / f"{key}_cutoffs.csv.gz")
        curves.append(pd.DataFrame(annual_wealth.T, index=risk.columns, columns=years.strftime("%Y-%m-%d")).rename_axis("candidate").reset_index().assign(**meta))
        block_tables.append(blocks.set_axis(risk.columns, axis=1).T.rename_axis("candidate").reset_index().assign(**meta))
        audit.append(dict(**meta, candidates=risk.shape[1], prediction_rows=risk.size, first_prediction=str(risk.index[0]), last_prediction=str(risk.index[-1])))
        print(f"Completed {key}: {len(result)} fixed setups", flush=True)
    ranking = pd.concat(rankings, ignore_index=True)
    assert len(ranking) == 3116 and not ranking.duplicated(["panel", "horizon", "internal_start", "recipe", "candidate"]).any()
    ranking.to_csv(out / "ranking.csv", index=False)
    pd.concat(curves, ignore_index=True).to_csv(out / "annual_wealth.csv.gz", index=False)
    pd.concat(block_tables, ignore_index=True).to_csv(out / "cohort_advantage.csv.gz", index=False)
    pd.DataFrame(audit).to_csv(out / "audit.csv", index=False)
    (out / "manifest.json").write_text(json.dumps({"source_manifest_sha256": sha(source / "manifest.json"),
         "start": START, "end": END, "terminal": str(TERMINAL), "contribution": 100, "contribution_count": len(CALENDAR),
         "candidates": len(ranking), "DCA": baseline, "method": "Fixed candidate identities; legacy annual F1 alert, full percentile rule with matured OOS history; DCA before first forecast."}, indent=2), encoding="utf-8")
    print(f"Verified {len(ranking)} setups; results at {out}", flush=True)


if __name__ == "__main__":
    main()
