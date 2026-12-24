"""Regression checks for the official calendar and paired accounting."""

import json

import numpy as np
import pandas as pd
import pytest

from scripts.run_reference_backtest import VALUATION_DATE, run_reference_backtest

PERIOD = "1982-2022"


@pytest.fixture(scope="module")
def reference_run(tmp_path_factory):
    return run_reference_backtest(tmp_path_factory.mktemp("reference"))


def test_official_backtest_calendar_and_portfolios(reference_run):
    output, comparison = reference_run
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["periods"] == [PERIOD]
    assert "equity_risk_premium" not in manifest["feature_candidates"]
    assert {path.name for path in output.iterdir() if path.is_dir()} == {PERIOD}

    folder = output / PERIOD
    signals = pd.read_csv(
        folder / "walk_forward_predictions.csv",
        index_col="date",
        parse_dates=["date", "contribution_date", "lightgbm_buy_date", "label_month_end"],
    )
    audit = pd.read_csv(folder / "fold_audit.csv")
    assert signals.index.equals(pd.date_range("1982-01-31", "2022-12-31", freq="ME"))
    assert len(audit) == 41
    assert (audit.fit_label_end < audit.early_stop_start).all()
    assert (audit.reserved_label_end < audit.origin).all()
    assert (audit.threshold_label_end < audit.origin).all()
    assert (audit.fit_rows.diff().dropna() > 0).all()
    assert (signals.label_month_end == signals.index + pd.offsets.MonthEnd(36)).all()
    pd.testing.assert_series_equal(
        signals.alert, signals.p0.gt(signals.threshold_p0), check_names=False
    )
    assert (signals.contribution_date > signals.index).all()
    assert (
        signals.loc[signals.alert, "lightgbm_buy_date"]
        > signals.loc[signals.alert, "label_month_end"]
    ).all()
    assert (
        signals.loc[~signals.alert, "lightgbm_buy_date"]
        == signals.loc[~signals.alert, "contribution_date"]
    ).all()
    assert (signals.lightgbm_buy_date <= VALUATION_DATE).all()

    assert comparison.period.tolist() == [PERIOD, PERIOD]
    assert comparison.strategy.tolist() == ["DCA", "LightGBM"]
    for strategy, result in comparison.set_index("strategy").iterrows():
        history = pd.read_csv(
            folder / f"{strategy.lower()}_daily.csv", index_col="date", parse_dates=True
        )
        flows = history.flow.loc[history.flow.gt(0)]
        assert (flows == 100).all() and flows.sum() == 49_200 == result.contributed
        assert flows.index.equals(pd.DatetimeIndex(signals.contribution_date))
        assert history.index[-1] == VALUATION_DATE
        times = (VALUATION_DATE - flows.index).days.to_numpy() / 365.25
        np.testing.assert_allclose(
            (flows * (1 + result.xirr_pct / 100) ** times).sum(), result.wealth
        )
        np.testing.assert_allclose(100 * (result.wealth / flows.sum() - 1), result.roi_pct)
        nav = (1 + history.daily_return).cumprod()
        drawdown = 100 * (nav / nav.cummax().clip(lower=1.0) - 1)
        np.testing.assert_allclose(drawdown.min(), result.max_drawdown_pct)


def test_repeat_run_preserves_prior_output(reference_run):
    first, first_summary = reference_run
    name = f"{PERIOD}/walk_forward_predictions.csv"
    previous_signals = (first / name).read_bytes()
    second, second_summary = run_reference_backtest(first.parent)
    assert first != second
    pd.testing.assert_frame_equal(first_summary, second_summary)
    assert (first / name).read_bytes() == (second / name).read_bytes() == previous_signals
