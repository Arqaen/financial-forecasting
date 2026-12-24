import numpy as np
import pandas as pd
import pytest

from scripts.compare_portfolio_policies import episode_check, exposures, run_grid, trend
from scripts.compare_signal_strategies import simulate


@pytest.mark.parametrize("cost", [0, 10, 25])
def test_portfolio_paths_and_final_reentry(cost):
    prices = pd.Series(np.linspace(45, 70, 260) + 10*np.sin(np.arange(260)/10),
                       index=pd.bdate_range("2000-01-03", periods=260))
    dates = pd.date_range("2000-01-31", periods=8, freq="ME")
    alerts = np.array([0, 1, 1, 0, 1, 0, 0, 1], bool)
    down = np.array([1, 0, 1, 1, 1, 1, 0, 1], bool)
    _, w = exposures(pd.DataFrame({"candidate":["test"]}), alerts[:, None], down)
    np.testing.assert_array_equal(w[:, -1], ~(alerts & down))
    result = run_grid(w, dates, prices, cost, prices.index[-1], risk=True)
    for i, weight in enumerate(w.T):
        stats, ledger = simulate(pd.DataFrame({"exposure":weight}, index=dates),
                                 prices, "rebalance_scaled", prices.index[-1], fee_bps=cost)
        for key in ["wealth", "fees", "roi_pct", "xirr_pct"]:
            assert result.at[i,key] == pytest.approx(stats[key])
        assert stats["terminal_cash"] == pytest.approx(0)
        assert ledger.flow.sum() == 800
    assert result.at[0, "delta_roi_pp"] == 0
    assert result.at[2, "episodes"] == 3


def test_trend_never_uses_future_closes():
    prices = pd.Series(np.arange(1., 701.), index=pd.bdate_range("2000-01-03", periods=700))
    dates = pd.date_range("2001-01-31", periods=12, freq="ME")
    prices.loc[dates[4]] = 10
    flags = trend(prices, dates)
    assert flags[4]
    prices.loc[prices.index > dates[4]] = 1
    np.testing.assert_array_equal(trend(prices, dates)[:5], flags[:5])


def test_skip_one_episode_reverts_to_dca():
    prices = pd.Series(np.arange(1., 401.), index=pd.bdate_range("2025-01-01", periods=400))
    dates = pd.date_range("2025-01-31", periods=8, freq="ME")
    w = np.array([1., 1., 0., 0., 1., 1., 1., 1.])
    result = run_grid(w[:, None], dates, prices, 10)
    event, = episode_check(w, dates, prices, 10, result.at[0, "roi_pct"])
    assert event["months"] == 2
    assert event["delta_without_pp"] == 0
    assert event["sale"] > dates[2] and event["reentry"] > dates[4]
    assert event["effect_pp"] < 0
