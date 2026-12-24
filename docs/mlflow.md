# MLflow experiments

The [default pipeline](../README.md#run-the-default-pipeline) tracks setup 2567 in a parent run with four stages. The explain stage logs the HistGradientBoosting model using the scikit-learn flavor. Set `--no-mlflow` to run with local outputs only.

The [reference backtest](../README.md#run-the-lightgbm-reference-backtest) saves its evaluation as local files. This page describes archived MLflow records and the separate model comparison studies.

## Open existing local runs

From the repository root with the project dependencies installed:

```bash
python -m mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///.mlflow/mlflow.db
```

Open <http://127.0.0.1:5000>. The existing metadata store is `.mlflow/mlflow.db`, and model files and diagnostics are in `.mlflow/artifacts/`. Look for runs in the `financial-forecasting` or `financial-forecasting-xgboost` experiments.

## Read historical runs

Each archived pipeline run has a parent record containing pipeline parameters, package versions,
the actual feature list, dataset date range, row count, types and SHA-256 fingerprint.
Child runs record the stages that ran:

| Child run | Logged information |
| --- | --- |
| `eda` | Correlation and target distribution figures |
| `walk-forward` | Mean validation metrics, baselines, ROI, metric histories indexed by fold, fold date ranges, actual model parameters and thresholds, predictions and scorecard CSVs, diagnostic figures |
| `rollout` | Out-of-sample metrics, baselines, ROI, threshold, training end date, parameters, predictions CSV and diagnostic figures; insufficient history is recorded as skipped |
| `explain` | In-sample diagnostics, latest probability, SHAP figures and the final model in its LightGBM or XGBoost flavor with input example, signature and pinned inference dependencies |

Walk-forward and rollout also save an `investment/` artifact folder with the ROI
comparison figure, monthly portfolio CSVs and `assumptions.json`. Walk-forward
compares DCA, the ML signal and modified value averaging; rollout compares DCA
and the ML signal. The signal contributes twice the monthly amount when
`pred=1` and zero when `pred=0`.

Compare `investment.<strategy>.final_roi_pct`, `final_value`,
`total_contributed` and `profit`, where strategy is `dca`, `signal` or
`value_averaging`. Monthly `roi_pct`, `value` and `invested` histories use
zero-based month steps; CSVs provide the calendar dates. The existing
`roi_dca_pct`, `roi_signal_pct` and `roi_value_averaging_pct` metrics remain
available. Capital contributions can differ between strategies. The simulations
use the recorded closing prices and exclude fees, dividends and cash interest.

For the minority class 0, compare `AP_0` (average precision using `1 - proba_up`)
and `recall_0` (recall using the saved predictions and their validation-selected
thresholds). Both are higher-is-better. In walk-forward runs these summarize all
out-of-sample predictions together; `AP_0_mean` and `recall_0_mean` are unweighted
means across folds, and `fold.AP_0` / `fold.recall_0` record their histories.
Folds with no actual zeros are undefined and omitted from these means and from
MLflow; an all-zero fold has AP 1. `pr_auc_mean` still measures class 1.
The `explain` stage labels these metrics `in_sample_AP_0` and
`in_sample_recall_0`; its classifier uses its default decision threshold.
For the decisions themselves, compare pooled `F1_0`, `precision_0`,
`detected_0` and `false_alarms_0`. A false alarm is a predicted 0 whose actual
label is 1. Counts include all months, including folds with no actual zeros.

## Class-0 policy comparison

To reproduce the class-0 policy comparison, run `python -m scripts.compare_negative_policies`
from the repository root and open the `class-zero-policies-h36` experiment.
Compare `development.F1_0` through December 2001 with `evaluation.F1_0`,
`evaluation.detected_0` and `evaluation.false_alarms_0` from January 2005
onward. The intervening three years allow the development labels to mature.
On the repository dataset the unweighted depth-2 model detected 17 of the
34 negatives in the later period, with 8 false alarms. Doubling the training
weight improved AP for class 0 but detected 13 negatives with 6 false alarms.
These periods are historical and the monthly 36-month outcomes overlap.

## History and feature availability comparison

Run `python -m scripts.compare_history_features` from the repository root.
The `history-and-features-h36` experiment compares the complete-case reference,
the same five features with earlier missing observations retained, and the longer
history with extra candidate features selected in each training window.
All three use depth 2, equal class weights, and the F1-class-1 threshold policy.

The default command produces both the common-period comparison and full-history
evaluations. Use `--evaluation-scope common` for the three runs from 1982 to 2022,
or `--evaluation-scope full` for the two longer-history runs from 1948 to 2022.
The full runs use data starting in December 1927, reserve the initial 20 years
before evaluation, and align their yearly test folds to January. Their prediction
and investment charts cover the full evaluated period.

For the common-period comparison, the reference's calendar determines the test
folds and internal validation dates; the longer histories extend the fitting block.
The full-period runs use the standard internal validation split over their growing
history. Each full run also records `shared_period.*` metrics for 1982 onward.
Extra features require 60
nonmissing fitting observations and variation; the five largest absolute Spearman
associations with the training target are added to the fixed base features.
The ranking uses neither validation targets nor test data. This is a univariate
screen for usefulness; the out-of-sample comparison tests whether it improves
the model. XGBoost receives missing feature values directly.

Each run saves its selected features and fit/validation dates in `folds/`,
comparison checks, predictions, diagnostic figures and investment strategy results.

## Docker tracking server

The optional Compose profile starts MLflow independently of Kafka, Spark and Airflow:

```bash
docker compose --env-file .env -f docker/docker-compose.yml --profile mlflow up -d mlflow
```

If no `.env` exists, copy `.env.example` first. The UI is available at
<http://127.0.0.1:5000>. The `mlflow_data` volume persists SQLite metadata and artifacts;
the server proxies artifact uploads, so clients do not need access to its filesystem.
Docker runs use a separate store from the default local SQLite database. Always point
training at the store whose UI you intend to inspect.

## Load a registered model

To load an existing registered LightGBM model, use its name and version from the registry:

```python
import mlflow
import mlflow.lightgbm

# Run from the repository root, or use the remote tracking server URI.
mlflow.set_tracking_uri("sqlite:///.mlflow/mlflow.db")
model = mlflow.lightgbm.load_model("models:/sp500-direction-lightgbm/1")
# X must contain the same ordered, engineered feature columns used for training.
probabilities = model.predict_proba(X)[:, 1]
```

The saved classifier consumes engineered features. Preprocessing is defined in
`models/src/features.py`. For an unregistered model, copy its model URI from the
`explain` run in the MLflow UI and pass it to `mlflow.lightgbm.load_model`.
Use `mlflow.xgboost.load_model` for saved XGBoost models.

See the official [LightGBM flavor API](https://mlflow.org/docs/latest/api_reference/python_api/mlflow.lightgbm.html)
and [tracking server documentation](https://mlflow.org/docs/latest/self-hosting/architecture/tracking-server/).
