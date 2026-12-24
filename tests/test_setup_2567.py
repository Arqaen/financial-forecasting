"""Regression checks for the fixed pipeline and its portfolio rule."""

import numpy as np
import pandas as pd
import pytest

from models import run_pipeline
from models.src import setup_2567
from models.src.estimators import model_parameters
from scripts.compare_ensembles import build_models


def test_default_pipeline_dispatches_to_atlas_setup(monkeypatch, tmp_path):
    observed = {}

    def capture(raw, directory, stage, tracker):
        observed.update(raw=raw, directory=directory, stage=stage)

    monkeypatch.setattr(run_pipeline, "load_raw_dataset", lambda: "snapshot")
    monkeypatch.setattr(setup_2567, "run_setup", capture)
    run_pipeline.run_pipeline(out_dir=tmp_path, use_mlflow=False)
    assert observed == {"raw": "snapshot", "directory": tmp_path, "stage": "all"}
    assert setup_2567.HORIZON == 48
    expected = build_models()["hist_gb"].get_params()
    for key, value in model_parameters("hist_gb").items():
        assert expected[key] == value
    with pytest.raises(ValueError, match="Setup 2567"):
        run_pipeline.run_pipeline(oversampling=True, use_mlflow=False)


def test_double_signal_requires_both_conditions_and_strict_threshold():
    dates = setup_2567.CALENDAR
    history = pd.date_range("1961-01-31", dates[-1], freq="ME")
    close = pd.Series(100.0, index=history)
    close.iloc[-4:] = [90.0, 80.0, 110.0, 70.0]
    frame = pd.DataFrame({"p0": [0.5, 0.6, 0.8, 0.4]}, index=dates[-4:])
    signals = setup_2567.portfolio_signals(frame, close, dates[0])
    assert signals.exposure.iloc[:-4].eq(1).all()
    np.testing.assert_array_equal(signals.exposure.iloc[-4:], [1, 0, 1, 1])
