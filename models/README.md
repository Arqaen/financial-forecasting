# Financial forecasting model

## Run setup 2567

```bash
python -m models.run_pipeline --no-mlflow
```

The default uses HistGradientBoosting at 48 months, without oversampling. Annual feature selection and the 0.50 risk cutoff with a ten-month trend filter reproduce the fixed setup from the strategy atlas. The [main README](../README.md#quantitative-strategy-simulation--benchmarking) reports the results.

| Stage | Outputs in `models/metrics/setup_2567/` |
| --- | --- |
| `eda` | Full-history feature correlations and target distribution |
| `walk-forward` | 39 yearly fits, 468 predictions, scorecard, daily portfolios and trade sensitivity |
| `rollout` | 2011–2020 review of annual predictions and a separate SPY portfolio |
| `explain` | Full-history model, input metadata, in-sample diagnostics and Tree SHAP plots |
| `all` | All stages and a manifest. Add `--publish-figures` to refresh the [gallery](../docs/images/setup_2567/README.md). |

Use `--stage` to run a single stage and `--out-dir` to choose another output directory. The explicit `--model lightgbm` and `--model xgboost` options select the earlier general pipeline. For the archived LightGBM comparison use the command below.

## Run the reference backtest

From the repository root:

```bash
python -m scripts.run_reference_backtest
```

The evaluation covers 1982–2022. The command loads the bundled S&P 500 closes and the archived feature snapshot. Gaps remain missing and equity risk premium is excluded because the P/E inputs lack release provenance. [Archived feature snapshot](reference/README.md)

Each January starts a new expanding LightGBM fold with a threshold selected by class-1 F1. All labels used for fitting and threshold selection mature before the fold begins. Class 0 represents a non-positive price return at 36 months. Both portfolios receive 100 per month, use next-session execution and are valued on 2 January 2026. LightGBM delays each flagged purchase by 36 months.

Each invocation creates a new folder under `models/backtest/reference/` with the comparison, fold and prediction CSVs, daily portfolio histories and input manifest. The archived 1962–2020 hybrid refit supports the historical SHAP figures. [Output inventory](../docs/experiments/reference-robustness.md#reproduce) · [Robustness audit](../docs/experiments/reference-robustness.md) · [Historical figure gallery](../docs/images/README.md)

## Data acquisition and updates (`get_data.py`)

The reference backtest uses the bundled datasets in `models/data/`. For a data update experiment, work in a separate checkout. The downloader's SPY source writes ETF prices to `sp500.csv`, the path used by the reference for the index.
```bash
# Refresh all downloadable market and macroeconomic datasets in the experiment checkout:
python models/get_data.py --all

# Download or update specific data sources:
python models/get_data.py --source spy    # SPY ETF
python models/get_data.py --source cape   # Shiller CAPE ratio
python models/get_data.py --source pmi    # ISM Manufacturing PMI
python models/get_data.py --source fred   # All St. Louis Fed FRED series
python models/get_data.py --source fred --fred-id M2SL  # Specific FRED series
```
