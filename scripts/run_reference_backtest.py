"""Run the official 36-month LightGBM backtest against equal-budget DCA."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import pandas as pd

from models.src.config import (
    DATA_DIR,
    DEFAULT_FEATURES,
    DEFAULT_HORIZON,
    DEFAULT_MODEL,
    MODELS_DIR,
    OVERSAMPLING_SEED,
)
from models.src.estimators import build_classifier, model_parameters
from models.src.features import create_targets
from scripts.compare_full_grid import make_folds, metrics, predict_fold
from scripts.compare_signal_strategies import next_session, simulate
from scripts.train_selected_model import ARCHIVED_FEATURES

DEFAULT_OUTPUT = MODELS_DIR / "backtest" / "reference"
PRICE_PATH = DATA_DIR / "sp500.csv"
FIRST_SIGNAL = pd.Timestamp("1982-01-31")
LAST_SIGNAL = pd.Timestamp("2022-12-31")
SIGNAL_PERIOD = f"{FIRST_SIGNAL.year}-{LAST_SIGNAL.year}"
TRAINING_START = "1962-01-31"
VALUATION_DATE = pd.Timestamp("2026-01-02")
LAST_LABEL_MONTH = VALUATION_DATE - pd.offsets.MonthEnd(1)
HORIZON = DEFAULT_HORIZON
MONTHLY_AMOUNT = 100
ARCHIVE_COLUMNS = [name for name in DEFAULT_FEATURES if name != "equity_risk_premium"]


def load_reference_inputs(last_signal):
    prices = pd.read_csv(PRICE_PATH, usecols=["Date", "Close"])
    if prices.empty or prices.Close.iloc[0] != "^GSPC":
        raise ValueError("Use the bundled ^GSPC price-index snapshot in models/data/sp500.csv")
    prices = prices.iloc[1:]
    close = pd.Series(prices.Close.astype(float).to_numpy(), index=pd.to_datetime(prices.Date))
    if (
        close.index.hasnans
        or not close.index.is_unique
        or not (np.isfinite(close) & close.gt(0)).all()
    ):
        raise ValueError("The S&P 500 snapshot must contain unique dates and valid closes")
    close = close.rename("Close").sort_index().loc[:VALUATION_DATE]
    if next_session(close.index, LAST_LABEL_MONTH) != VALUATION_DATE:
        raise ValueError("The common valuation session is missing from the S&P 500 snapshot")

    # Label construction uses actual monthly closes, with no carry-forward across missing months.
    monthly = close.loc[TRAINING_START[:7] : LAST_LABEL_MONTH].resample("ME").last()
    label_calendar = pd.date_range(TRAINING_START, LAST_LABEL_MONTH, freq="ME")
    if not monthly.index.equals(label_calendar) or monthly.isna().any():
        raise ValueError("The S&P 500 snapshot must cover every label month")
    target = create_targets(monthly.to_frame(), HORIZON).target.loc[:last_signal]
    if target.isna().any() or target.index[-1] != last_signal:
        raise ValueError("Every signal needs an observed 36-month price label")

    archive = pd.read_csv(ARCHIVED_FEATURES, index_col="fecha", parse_dates=True)
    archive = archive.loc[TRAINING_START:last_signal]
    if not archive.index.equals(target.index):
        raise ValueError("The archive must contain one ordered row per decision month")
    decision_months = archive.index.to_period("M")
    for feature in ARCHIVE_COLUMNS:
        present = archive[feature].notna()
        observed = pd.PeriodIndex(archive[f"{feature}_obs"], freq="M")
        # Credit can use the current month when that month's vintage was already available.
        min_age = 0 if feature == "credit_spread" else 1
        age = decision_months.asi8[present] - observed.asi8[present]
        if (
            not np.array_equal(present, observed.notna())
            or not np.isfinite(archive.loc[present, feature]).all()
            or not ((min_age <= age) & (age <= 4)).all()
        ):
            raise ValueError(f"Invalid archived values or observation dates for {feature}")
    return close, target.astype(int), archive[ARCHIVE_COLUMNS]


def evaluate_portfolios(predictions, close, fold_audit, output):
    signals = predictions.copy()
    expected = pd.date_range(FIRST_SIGNAL, LAST_SIGNAL, freq="ME")
    if not signals.index.equals(expected):
        raise ValueError(f"Incomplete signal calendar for {SIGNAL_PERIOD}")
    signals["label_month_end"] = signals.index + pd.offsets.MonthEnd(HORIZON)
    signals["contribution_date"] = [next_session(close.index, date) for date in signals.index]
    due = signals.label_month_end.where(signals.alert, signals.index)
    signals["lightgbm_buy_date"] = [next_session(close.index, date) for date in due]
    expected_flows = pd.Series(MONTHLY_AMOUNT, index=signals.contribution_date)

    folder = output / SIGNAL_PERIOD
    folder.mkdir()
    rows = []
    for name, policy, buy_dates in (
        ("DCA", "dca", signals.contribution_date),
        ("LightGBM", f"delay_{HORIZON}", signals.lightgbm_buy_date),
    ):
        result, history = simulate(signals, close, policy, VALUATION_DATE)
        pd.testing.assert_series_equal(
            history.loc[history.flow.gt(0), "flow"],
            expected_flows,
            check_names=False,
            check_dtype=False,
        )
        expected_wealth = (MONTHLY_AMOUNT / close.loc[buy_dates]).sum() * close.loc[VALUATION_DATE]
        np.testing.assert_allclose(result["wealth"], expected_wealth, rtol=1e-12)
        np.testing.assert_allclose(result["terminal_cash"], 0, atol=1e-8)
        history.to_csv(folder / f"{name.lower()}_daily.csv")
        rows.append({"period": SIGNAL_PERIOD, "strategy": name, **result})

    signals.to_csv(folder / "walk_forward_predictions.csv", index_label="date")
    fold_audit.to_csv(folder / "fold_audit.csv")
    report = metrics(signals)
    (folder / "classification.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return rows


def run_reference_backtest(output_root=DEFAULT_OUTPUT):
    close, target, values = load_reference_inputs(LAST_SIGNAL)
    parameters = model_parameters()
    template = build_classifier(DEFAULT_MODEL, **parameters)
    years = range(FIRST_SIGNAL.year, LAST_SIGNAL.year + 1)
    folds, audit = make_folds(values, target, HORIZON, "previous", years=years)
    predictions = []
    for fold, row in zip(folds, audit):
        fit, _, reserved, _, threshold, _, test, _ = fold
        if test.isna().all(axis=1).any():
            raise ValueError(f"No eligible decision inputs in the fold starting {row['origin']}")
        row.update(
            fit_start=fit.index[0],
            fit_rows=len(fit),
            reserved_end=reserved.index[-1],
            reserved_label_end=reserved.index[-1] + pd.offsets.MonthEnd(HORIZON),
            threshold_start=threshold.index[0],
            threshold_rows=len(threshold),
            signal_end=test.index[-1],
        )
        predictions.append(predict_fold(template, {}, DEFAULT_MODEL, fold, True)[0])

    predictions = pd.concat(predictions)
    fold_audit = pd.DataFrame(audit).set_index("origin")
    output_root = Path(output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix=f"{SIGNAL_PERIOD}-", dir=output_root))
    results = evaluate_portfolios(predictions, close, fold_audit, output)
    summary = pd.DataFrame(results)
    summary.to_csv(output / "comparison.csv", index=False)
    manifest = {
        "periods": [SIGNAL_PERIOD],
        "model": DEFAULT_MODEL,
        "parameters": parameters,
        "oversampling_seed": OVERSAMPLING_SEED,
        "feature_panel": "archived vintages only; gaps are missing",
        "feature_candidates": ARCHIVE_COLUMNS,
        "training_start": TRAINING_START,
        "refit_months": 12,
        "horizon_months": HORIZON,
        "monthly_contribution": MONTHLY_AMOUNT,
        "valuation_date": VALUATION_DATE.date().isoformat(),
        "purchase_fee_bps": 0,
        "cash_interest_rate": 0,
        "input_sha256": {
            path.relative_to(MODELS_DIR).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (PRICE_PATH, ARCHIVED_FEATURES)
        },
        "package_versions": {
            name: version(name) for name in ("lightgbm", "numpy", "pandas", "scikit-learn", "scipy")
        },
    }
    # Publish the completion marker only after the run files and manifest are written.
    temporary = output / "manifest.tmp"
    temporary.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.rename(output / "manifest.json")
    return output, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Parent for new run folders (default: models/backtest/reference)",
    )
    args = parser.parse_args()
    output, summary = run_reference_backtest(args.out_dir)
    columns = [
        "period",
        "strategy",
        "contributed",
        "wealth",
        "roi_pct",
        "xirr_pct",
        "max_drawdown_pct",
    ]
    print(summary[columns].round(2).to_string(index=False))
    print(f"Saved backtest to {output}")


if __name__ == "__main__":
    main()
