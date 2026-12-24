"""Temporal and accounting regression tests for annual nested evaluation."""

import numpy as np
import pandas as pd
import pytest

from models.src.nested_walk_forward import (
    economic_thresholds, prepare_annual_fold, predict_annual, select_candidates, sufficient_history,
)
from models.src.walk_forward import mature_index
from scripts.compare_ensembles import build_models
from scripts.compare_signal_strategies import simulate
from scripts.report_nested_walk_forward import TERMINAL, opportunities, fast_portfolio, select_in_january, summarize
from scripts.run_nested_walk_forward import load_inputs, train_group


@pytest.fixture(scope="module")
def inputs():
    return load_inputs()


def test_real_maturity_counts_and_activation(inputs):
    _, panels = inputs
    origins = {6: 1995, 12: 1995, 24: 2002, 36: 2003, 48: 2004, 60: 2004}
    counts = {6: 72, 12: 57, 24: 35, 36: 37, 48: 33, 60: 28}
    for h, first in origins.items():
        _, target = panels["hybrid", h]
        internal = target.loc["1982":]
        mature = mature_index(internal.index, h, pd.Timestamp("2005-01-31"))
        assert mature[-1] + pd.offsets.MonthEnd(h) == pd.Timestamp("2004-12-31")
        assert internal.loc[mature].eq(0).sum() == counts[h]
        eligible = [y for y in range(1995, 2021) if sufficient_history(internal.loc[mature_index(internal.index, h, pd.Timestamp(y, 1, 31))])]
        assert eligible[0] == first


def test_future_changes_do_not_affect_january_selection(inputs):
    close, panels = inputs
    _, target = panels["archive", 36]
    index = target.loc["1972":].index
    rng = np.random.default_rng(42)
    risk = pd.DataFrame(rng.random((len(index), 3)), index=index, columns=["a", "b", "c"])
    groups = {("previous", False, "a"): ["a", "b"], ("previous", False, "c"): ["c"]}
    origin = pd.Timestamp("2005-01-31")
    original = select_in_january(risk, target, groups, 36, origin, close)
    modified = target.copy()
    modified.loc[modified.index + pd.offsets.MonthEnd(36) >= origin] = 1 - modified.loc[modified.index + pd.offsets.MonthEnd(36) >= origin]
    changed_risk = risk.copy()
    changed_risk.loc[changed_risk.index >= origin] = 1 - changed_risk.loc[changed_risk.index >= origin]
    changed_close = close.copy()
    changed_close.loc[origin:] *= 2
    altered = select_in_january(changed_risk, modified, groups, 36, origin, changed_close)
    assert original[2:5] == altered[2:5]
    pd.testing.assert_frame_equal(original[-1], altered[-1])
    assert (original[-1].delayed_date < origin).all()
    assert original[0].index[-1] + pd.offsets.MonthEnd(36) < origin


def test_future_inputs_do_not_affect_prediction_and_early_stop_purge(inputs):
    _, panels = inputs
    x, y = panels["archive", 36]
    origin = pd.Timestamp("1995-01-31")
    original = prepare_annual_fold(x, y, 36, "previous", 1995)
    changed = x.copy()
    changed.loc[changed.index > origin] = 1000
    modified = y.copy()
    modified.loc[modified.index + pd.offsets.MonthEnd(36) >= origin] = 1 - modified.loc[modified.index + pd.offsets.MonthEnd(36) >= origin]
    altered = prepare_annual_fold(changed, modified, 36, "previous", 1995)
    assert original[1].index[-1] + pd.offsets.MonthEnd(36) < origin
    assert original[4].index[-1] + pd.offsets.MonthEnd(36) < original[6].index[0]
    model = build_models()["logistic_l2"]
    np.testing.assert_equal(predict_annual(model, {}, "logistic_l2", original, True)[0][0],
                            predict_annual(model, {}, "logistic_l2", altered, True)[0][0])


def test_economic_threshold_respects_strict_cut_and_dca_fallback():
    dates = pd.date_range("2000-01-31", periods=20, freq="ME")
    risk = pd.DataFrame({"signal": np.arange(20) / 20, "constant": 0.5}, index=dates)
    immediate = pd.Series(100.0, index=dates)
    delayed = immediate.copy()
    delayed.iloc[-4:] = 150
    cuts, alerts = economic_thresholds(risk, immediate, delayed)
    assert alerts.tolist() == [4, 0]
    assert risk.signal.gt(cuts[0]).sum() == 4
    assert np.isinf(cuts[1])
    cuts, _ = economic_thresholds(risk, immediate, immediate - 1)
    assert np.isinf(cuts).all()


def test_dca_controls_and_daily_equality(inputs):
    close, _ = inputs
    for start, end, expected in [(1995, 2020, 445.9907), (2005, 2020, 332.0114), (1995, 2022, 418.7370)]:
        dates = pd.date_range(f"{start}-01-31", f"{end}-12-31", freq="ME")
        signals = pd.DataFrame({"alert": False}, index=dates)
        dca, daily = simulate(signals, close, "dca", TERMINAL)
        other, same = simulate(signals, close, "delay_36", TERMINAL)
        assert dca["roi_pct"] == pytest.approx(expected, abs=0.0001)
        assert dca["contributed"] == len(dates) * 100
        assert dca == other
        pd.testing.assert_frame_equal(daily, same)


def test_fast_accounting_matches_daily_simulator(inputs):
    close, panels = inputs
    _, target = panels["archive", 36]
    dates = target.loc["2005":"2020"].index
    frame = pd.DataFrame(dict(actual=target.loc[dates], p0=0.2, baseline_p0=0.2,
                              alert=np.arange(len(dates)) % 5 == 0), index=dates)
    fast = fast_portfolio(frame.alert, opportunities(close, dates, 36, TERMINAL))
    result, _ = summarize(frame, close, 36)
    for key in ("wealth", "roi_pct", "xirr_pct", "dca_xirr_pct", "delta_xirr_pp"):
        assert fast[key] == pytest.approx(result[key], abs=1e-8)
    dca, _ = simulate(frame, close, "dca", TERMINAL, fee_bps=10, cash_rate=0.02)
    result, _ = summarize(frame, close, 36, fee=10, rate=0.02)
    assert result["dca_roi_pct"] == pytest.approx(dca["roi_pct"], abs=1e-8)
    assert result["dca_xirr_pct"] == pytest.approx(dca["xirr_pct"], abs=1e-8)


def test_checkpoint_resume_and_recompute(inputs, tmp_path):
    _, panels = inputs
    x, y = panels["archive", 36]
    folds = [prepare_annual_fold(x, y, 36, "previous", 1995)]
    (tmp_path / "checkpoints").mkdir()
    args = ("archive", 36, "previous", False, "logistic_l2", folds, [], tmp_path)
    name, status = train_group(*args)
    assert status == "completed"
    path = tmp_path / "checkpoints" / f"{name}.npz"
    with np.load(path) as file:
        original = {key: file[key] for key in file.files}
    assert train_group(*args)[1] == "cached"
    path.unlink()
    assert train_group(*args)[1] == "completed"
    with np.load(path) as file:
        for key in original:
            np.testing.assert_array_equal(original[key], file[key])


def test_selection_abstains_without_two_class_sample():
    index = pd.date_range("1982-01-31", periods=120, freq="ME")
    risk = pd.DataFrame({"a": 0.1}, index=index)
    target = pd.Series(1, index=index)
    assert select_candidates(risk, target, {("previous", False, "a"): ["a"]}) == (None, None, [])
