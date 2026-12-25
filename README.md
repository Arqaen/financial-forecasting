# Financial Forecasting

![Python](https://img.shields.io/badge/python-3.10%2B-blue?logo=python&logoColor=white)
[![CI](https://github.com/Arqaen/financial-forecasting/actions/workflows/ci.yml/badge.svg?branch=quant)](https://github.com/Arqaen/financial-forecasting/actions/workflows/ci.yml)
![Machine Learning](https://img.shields.io/badge/ML-HistGradientBoosting%20%7C%20SHAP-189AB4?logo=scikitlearn&logoColor=white)
![Validation](https://img.shields.io/badge/validation-Purged%20Walk--Forward-success)
![License](https://img.shields.io/badge/license-MIT-green)

The default pipeline runs **setup 2567**, an annual HistGradientBoosting model for the S&P 500 with a 48-month horizon. It moves the portfolio to cash when the model flags risk and the index closes below its ten-month moving average.

With 100 units contributed each month from 1962 through 2020, the strategy earned **8.75% annualized** versus **8.27% for DCA** on the price index. The SPY comparison from 1995 includes dividends and trading costs. Its entire advantage came from one exit in March 2020. These are retrospective results.

[Run the pipeline](#run-the-default-pipeline) · [Why setup 2567](#how-setup-2567-was-selected) · [Results and trades](#quantitative-strategy-simulation--benchmarking) · [All 60 figures](docs/images/setup_2567/README.md)

---

## Table of Contents

- [Core Analytical Focus: Financial Machine Learning](#core-analytical-focus-financial-machine-learning)
  - [Quantitative Problem Formulation](#quantitative-problem-formulation)
  - [Macroeconomic & Market Data Engine](#macroeconomic--market-data-engine)
  - [Publication lags and data revisions](#publication-lags-and-data-revisions)
  - [Feature Engineering Taxonomy](#feature-engineering-taxonomy)
- [Modeling & Validation Architecture](#modeling--validation-architecture)
  - [Target Variable Construction](#target-variable-construction)
  - [Purged Walk-Forward Cross-Validation & Temporal Embargo](#purged-walk-forward-cross-validation--temporal-embargo)
  - [Model Configuration & Double Signal](#model-configuration--double-signal)
  - [Evaluation Metrics](#evaluation-metrics)
  - [How setup 2567 was selected](#how-setup-2567-was-selected)
  - [Earlier model and strategy experiments](#earlier-model-and-strategy-experiments)
  - [Explainable AI (XAI) via Tree SHAP](#explainable-ai-xai-via-tree-shap)
- [Quantitative Strategy Simulation & Benchmarking](#quantitative-strategy-simulation--benchmarking)
- [Optional data engineering proof of concept](#data-engineering-proof-of-concept-poc)
  - [Streaming & Lakehouse Ingestion Pipeline](#streaming--lakehouse-ingestion-pipeline)
  - [Decoupled Architecture Rationale](#decoupled-architecture-rationale)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [How to Run](#how-to-run)
  - [1. Forecasting Pipeline](#1-forecasting-pipeline)
    - [Load the fitted setup 2567 model](#load-the-fitted-setup-2567-model)
  - [2. Data Engineering Infrastructure (PoC)](#2-data-engineering-infrastructure-poc)
- [Research Artifacts & Diagnostic Outputs](#research-artifacts--diagnostic-outputs)
- [Roadmap](#roadmap)
- [License & Disclaimer](#license--disclaimer)

---

## Core Analytical Focus: Financial Machine Learning

```mermaid
flowchart TD
    A[Bundled S&P 500 daily closes] --> C[Monthly features and 48-month labels]
    B[Hybrid macroeconomic and market data] --> C
    C --> D[Annual purged walk-forward HistGB fits]
    D --> E[Monthly probabilities and alerts]
    E --> F[Predictive metrics and fold audit]
    E --> G[Double-signal portfolio and DCA]
```

### Quantitative Problem Formulation

Financial time series exhibit non-stationarity, regime shifts, and low signal-to-noise ratios. Standard short-term predictive setups often degenerate into noise fitting. 

This project formulates market directional forecasting as a **macroeconomic regime classification task** over a medium-to-long-term forecast horizon (**48 months** / 4 years). By modeling the fundamental macroeconomic cycle—monetary liquidity, credit spreads, real interest rates, and structural equity valuations—the objective is to estimate the conditional probability:

$$\mathbb{P}\left(\text{Close}_{t+h} > \text{Close}_t \mid \mathcal{F}_t\right)$$

where $\mathcal{F}_t$ represents the information filtration available at calendar time $t$ without future leakage.

---

### Macroeconomic & Market Data Engine

The repository includes monthly and quarterly macroeconomic, monetary, credit and market series spanning over 70 years. The following sources support the broader research pipeline.

| Domain | Series & Indicators | Analytical Significance |
| :--- | :--- | :--- |
| **Broad Market** | S&P 500 (`Close`), VIX (`VIX_Close`), US Dollar Index (`DXY`) | Equity trend, volatility regime, currency pressure |
| **Valuation** | S&P 500 P/E Ratio, Shiller CAPE Ratio | Mean-reversion baselines and structural over/undervaluation |
| **Economic Growth** | Real GDP (`GDPC1`), Unemployment Rate (`UNRATE`), Total Vehicle Sales (`TOTALSA`) | Macro cycle phase identification and recession tracking |
| **Monetary & Liquidity** | M2 Money Supply (`M2SL`), Fed Balance Sheet (`WALCL`), Effective Fed Funds Rate (`FEDFUNDS`) | Central bank liquidity expansion/contraction cycles |
| **Interest Rates & Yields** | 10Y Treasury Yield (`DGS10`), 10Y-3M Spread (`T10Y3M`), 10Y-2Y Spread (`T10Y2Y`), 10Y TIPS (`DFII10`) | Yield curve inversions, term premia, real discount rates |
| **Inflation Expectations** | 10Y Breakeven Inflation (`T10YIE`), Atlanta Fed Sticky CPI (`CORESTICKM159SFRBATL`) | Long-term inflation pricing and structural inflation regimes |
| **Credit & Risk Premia** | Moody's Baa/Aaa Spreads (`BAA`, `AAA`), High Yield Spreads (`BAMLH0A0HYM2`), Chicago Fed NFCI | Corporate default risk, market stress, and credit contraction |
| **Housing & Leading Indicators** | Building Permits (`PERMIT`), Housing Starts (`HOUST`), Leading Index (`USSLIND`) | Early-cycle macroeconomic leading activity |

---

### Publication lags and data revisions

A critical failure mode in academic and financial machine learning is **lookahead bias** (*data leakage*): training models with economic data timestamped on reference dates rather than when the data was actually published to market participants.

Setup 2567 applies publication lags and uses archived observations where available for credit, unemployment, money supply and permits. The hybrid panel also contains revised data. The separate archived LightGBM study uses only release-dated inputs.

- **Quarterly GDP (`GDPC1`):** Shifted by $+3$ months (quarterly reporting and revision delay).
- **Monthly Indicators (`UNRATE`, `PERMIT`, `M2SL`, `HOUST`, `TOTALSA`, `WALCL`, `CORESTICKM159SFRBATL`):** Shifted by $+1$ month.
- **Archived LightGBM input coverage.** The archived LightGBM backtest leaves archive gaps missing. The historical P/E series lacks documented release dates, so equity risk premium (ERP) is excluded. [Coverage by feature and period](docs/experiments/reference-robustness.md#point-in-time-inputs)

---

### Feature Engineering Taxonomy

The feature engine transforms raw series into horizon-adapted, economically grounded predictors across five key domains:

```text
Feature Engineering Pipeline
├── 1. Valuation & Risk Premia
│   ├── Equity Risk Premium (ERP):  1 / P/E minus the 10Y Treasury yield in decimal form
│   ├── S&P 500 Earnings Yield:     EY = 1 / P/E
│   ├── CAPE Earnings Yield:        CAPE_EY = 1 / CAPE
│   └── Value-Momentum Interaction: EY * Rate_of_Change(h)
│
├── 2. Monetary & Liquidity Dynamics
│   ├── M2 Year-over-Year Growth:   M2_YoY = pct_change(M2, 12)
│   ├── Liquidity Impulse:          M2_YoY - GDP_YoY
│   ├── Central Bank Balance Trend: pct_change(WALCL, 6) - pct_change(WALCL, 12)
│   └── Fed Funds 3-Month Change:   diff(FEDFUNDS, 3)
│
├── 3. Credit Stress & Yield Curves
│   ├── Corporate Credit Spread:    BAA - AAA
│   ├── High-Yield Spread Momentum: diff(BAMLH0A0HYM2, 3)
│   ├── Credit Impulse & Stress:    -diff(HY_Spread, 12) / diff(HY_Spread, 6)
│   ├── Yield Curve Slopes:         10Y Yield - 3M T-Bill (T10Y3M) / 10Y-2Y
│   └── Real Interest Rate:         10Y TIPS - Sticky CPI Core
│
├── 4. Volatility & Sentiment
│   ├── VIX Level & 3-Month Trend:  pct_change(VIX, 3)
│   ├── VIX 12-Month Rolling Z-Score: (VIX - MA12(VIX)) / STD12(VIX)
│   └── Volatility Regime Ratio:    VIX / MA12(VIX)
│
└── 5. Horizon-Scaled Technical Momentum
    ├── Adaptive EMAs:              EMA(short=h/2), EMA(mid=h), EMA(long=2*h)
    ├── EMA Distance & Spreads:     Close / EMA(mid) - 1.0, EMA(short) / EMA(long) - 1.0
    ├── 14-Month Rolling RSI:       Relative Strength Index on monthly close
    ├── Horizon Rate of Change:     ROC(h) = (Close_t / Close_{t-h}) - 1.0
    └── 12-Month Rolling Drawdown:  Close_t / max(Close_{t-12..t}) - 1.0
```

---

## Modeling & Validation Architecture

### Target Variable Construction

For a given prediction horizon $h$ ($h = 48$ months):

- **Continuous Log-Return (Regression Target):**

$$
y_{\text{reg}, t} = \ln\left(\frac{\text{Close}_{t+h}}{\text{Close}_t}\right)
$$

- **Binary Directional Label (Classification Target):**

$$
y_{\text{cls}, t} = \mathbb{I}\left(\text{Close}_{t+h} > \text{Close}_t\right) = \begin{cases}
1 & \text{if forward return } > 0 \\
0 & \text{otherwise}
\end{cases}
$$

All target calculations are strictly excluded from the feature space during model training.

---

### Purged Walk-Forward Cross-Validation & Temporal Embargo

Standard $K$-Fold cross-validation is fundamentally flawed for financial time series: it randomly samples observations, inducing lookahead bias and serial correlation leakage. When predicting multi-step forward returns ($h > 1$), overlapping label windows introduce severe dependency between adjacent samples.

The pipeline produces 468 monthly predictions from January 1982 through December 2020. Each January it fits a new model on an expanding history starting in 1962. Training labels mature before the reserved validation block, and all validation labels mature before the test year. The [annual fold audit](docs/images/setup_2567/fold_audit.csv) lists the dates and features for each fit.

![HistGB monthly predictions and S&P 500 prices](docs/images/setup_2567/walk_forward_classification.png)

### Model Configuration & Double Signal

- **Estimator.** HistGradientBoostingClassifier uses 100 iterations, a learning rate of 0.05, at most seven leaves per tree, at least 15 samples per leaf, L2 regularization of 1 and seed 42. Early stopping and oversampling are disabled.
- **Feature selection.** Each training window ranks eligible variables by absolute Spearman correlation with the target. It keeps up to eight, skipping pairs with absolute correlation of 0.90 or more. Eligibility requires 60 observed values and variation. The historical candidate pool uses the levels of housing starts and vehicle sales.
- **Trading rule.** A risk alert requires a probability above 0.50 for a non-positive 48-month price return. The portfolio switches to cash only when the index also closes below its trailing ten-month average, including the current close. The portfolio returns to full equity when either condition ends.

![Risk estimates, threshold and equity allocation](docs/images/setup_2567/walk_forward_double_signal.png)

### Evaluation Metrics

The model flagged 48 months, including 26 of the 79 months with non-positive forward returns. Class-0 precision was 54.17%, recall was 32.91% and F1 was 0.409. Average precision was 0.445 against a prevalence of 0.169. ROC AUC was 0.619 and Brier score was 0.143.

![Class-0 ROC and precision–recall curves](docs/images/setup_2567/walk_forward_roc_pr.png)

[Full scorecard](docs/images/setup_2567/scorecard.csv) · [Confusion matrix](docs/images/setup_2567/walk_forward_confusion_matrix.png) · [Feature frequency](docs/images/setup_2567/feature_selection_frequency.png)

The 2011–2020 review uses the final 120 annual walk-forward predictions. All 120 realized returns were positive, so class-0 average precision, recall and ROC AUC are undefined.

### How setup 2567 was selected

The DCA strategy atlas compared **3,116 fixed setups** and **28 annual selectors**. LightGBM 2624 led the weighted predictive ranking after the economic tests. The default pipeline uses **HistGradientBoosting 2567** because it ranked highest among the three finalists with positive Brier skill.

#### Models and investment rules

Each fixed setup keeps its model family, hyperparameters, horizon, feature policy and oversampling choice across annual refits. The [evaluation plan](plan.md) lists the 41 hyperparameter combinations across six model families.

- **Hybrid data.** Each of two fitting procedures covered 1,476 setups (41 combinations × 6 horizons × 3 feature policies × 2 oversampling choices). The historical procedure reserves a purged validation block. The full procedure trains on all available mature labels.
- **Archived releases.** At 36 months, the full procedure tested 82 setups for each first signal year (1972 and 1982), using the original features available in the archive.
- **Annual selection.** Each January, 24 hybrid and 4 archive selectors could choose a new model. Half also considered equal-weight probability ensembles. They ranked mature out-of-sample predictions by class-0 average precision, breaking ties by lower Brier score. They used DCA when mature labels were unavailable.

The atlas tested six rules for each fixed setup, giving **18,696 model–rule pairs** per calendar. Each pair faced DCA with the same monthly contributions, asset and costs in the [1962 and 1995 simulations](#quantitative-strategy-simulation--benchmarking). The 28 annual selectors generated another 168 comparisons from 1995. A ten-month moving average alone provided a trend benchmark.

The table counts fixed setups that beat DCA on cumulative ROI in both calendars, then passed each additional filter. A win required an advantage above 0.00000001 percentage points.

| Rule | Action on alert | Both calendars | Also passed five tests | All immediate neighbours also passed |
| --- | --- | ---: | ---: | ---: |
| Calibrated delay | Defer the month's contribution by the forecast horizon using a validation F1 or economic threshold | 12 | 4 | 0 |
| Delay at 50% | Defer the contribution by the forecast horizon | 6 | — | — |
| Cash reserve | Save 100 and buy up to 200 in favourable months from available cash | 35 | 25 | 5 |
| Full exit | Move entirely to cash | 47 | 9 | 0 |
| Half equity | Rebalance to 50% equity and 50% cash | 60 | 9 | 0 |
| Double signal | Move entirely to cash if the index also closes below its ten-month average | **374** | **72** | **23** |

The last five rules use a risk probability above 50%. Portfolio rules restore full equity when the exit condition ends. The atlas lacks the five sensitivity tests for the delay at 50%. Purchase rules use excess XIRR and test 2% interest on cash in place of the 2009 restart described below.

#### Retrospective selection

The double signal had the most setups that passed every filter. The selection used the stored atlas results without retraining.

1. **Economic sensitivity.** Require positive excess ROI over DCA in five separate scenarios. Charge 0.10% per trade in the 1962 simulation, charge 0.25% in the 1995 simulation, restart in 2009, suppress signals in 1998–2002, or suppress signals in 2005–2008.
2. **Local stability.** Require at least one immediate neighbour and require every neighbour to beat both DCA benchmarks and pass all five tests. A neighbour moves one hyperparameter by one grid step with all other settings fixed. For 2567, the three changes are seven leaves to three or fifteen, or a learning rate of 0.05 to 0.025.
3. **Predictive ranking.** Rank each metric across all 3,116 fixed setups, averaging tied ranks. Divide each rank by 3,116 and multiply the weighted sum by 100. The weights are 30% for class-0 average precision divided by class-0 prevalence, 20% for class-0 precision, 15% each for class-0 F1 and recall, and 10% each for ROC AUC and Brier skill. The ranking uses the atlas's reported Brier skill because its reference forecast is unspecified.

All **23 finalists** used a 48-month horizon, the historical fitting procedure and hybrid data from 1982. The three candidates below selected up to eight features annually and used a learning rate of 0.05. XIRR differences are annual percentage points above each calendar's DCA.

| Setup | Model | Leaves | Oversampling | Score | Brier skill | XIRR gap, S&P 500 | XIRR gap, SPY | SPY months in cash |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 2624 | LightGBM | 15 | Yes | **94.27** | −2.13% | +0.482 | +0.974 | 3 |
| 2567 | HistGradientBoosting | 7 | No | 93.48 | **+6.23%** | +0.482 | +1.041 | 1 |
| 2622 | LightGBM | 3 | Yes | 90.35 | −32.20% | +0.755 | +1.672 | 22 |

Setup 2567 also had higher class-0 precision than 2624 (54.17% versus 39.47%). Setup 2622 earned more than either on both calendars and limited the SPY drawdown to 45.47% versus 55.19% for the other two. Its precision was 26.67%.

The calendars overlap and the selection used both histories. The stability test covers only adjacent hyperparameters. Shortening the forecast horizon from 48 to 36 months while keeping the other settings of 2567 produced setup 2075, which lagged DCA on both calendars. Independent confirmation requires a reserved period or prospective evaluation with data available at each decision date.

### Earlier model and strategy experiments

The historical [LightGBM reference backtest](#run-the-lightgbm-reference-backtest) uses a 36-month target and random oversampling of class 0 to 1:1. It uses binary logistic loss, 100 trees, three leaves, learning rate 0.025, minimum 15 samples per leaf and L2 regularization 1.0. The seed is 42. Oversampling is confined to the fitting block. The threshold maximizes class-1 F1 on historical validation in each fold.

The archived LightGBM candidates are `credit_spread`, `unemp_change_12m`, `m2_yoy` and `permit_yoy`. Each enters when its purged fitting block contains at least 60 archived observations with variation. The first fold uses unemployment alone. ERP was the fifth feature in the historical hybrid model. [First eligible folds and source coverage](docs/experiments/reference-robustness.md#point-in-time-inputs)

**What was tested.** We compared XGBoost, regularized logistic regression, Random Forest, Extra Trees, HistGradientBoosting and LightGBM, plus validation-selected probability ensembles. The grid covered 6-, 12-, 24-, 36-, 48- and 60-month targets, with and without oversampling, using the original variables, a broad feature pool and up to eight variables selected within each fitting window. There were 1,476 individual configurations and 72 ensemble/selector results. Hyperparameters were selected by development AP₀ (1982–1999), then evaluated on the common 2005–2020 test calendar with temporal purging and mature labels.

| Metric | Historical hybrid LightGBM, corrected ERP |
| --- | ---: |
| Development AP₀ / class-0 prevalence, 1982–1999 | 0.061 / 0.079 |
| Test AP₀ / ROC-AUC, 2005–2020 | 0.765 / 0.949 |
| Test class-0 precision / recall / F1 | 0.571 / 0.471 / 0.516 |
| Test unfavourable months detected / total | 16 / 34 |
| Test false alarms | 12 |
| Annualized test strategy XIRR / DCA XIRR | 11.20% / 10.98% |
| Cumulative test strategy ROI / DCA ROI | 345.28% / 332.01% |

The backtest uses equal monthly contributions, purchases at the next trading session's close, and a 36-month delay for contributions flagged as risky. Deferred cash earns 0% and all holdings are valued on 2 January 2026. The price-index reference excludes dividends, fees and taxes. XIRR annualizes return using each contribution's date and amount.

LightGBM with five features and 1:1 oversampling led the 36-month development comparison. HistGradientBoosting without oversampling had the highest retrospective ROI (354.87%). The grid used inconsistent units for ERP. The table above reports the historical hybrid configuration after refitting with consistent units. [Original grid](docs/experiments/multihorizon-grid/results.md) · [Methodology](docs/experiments/multihorizon-grid/methodology.md) · [Hybrid LightGBM metrics](models/artifacts/selected_lightgbm_erp_corrected/verification.json)

In the historical 2005–2020 sensitivity audit, the hybrid result of **+13.27 pp** cumulative ROI versus DCA fell to **−3.27 pp** when ERP was removed and to **−4.45 pp** with archived observations alone. The archived 1982–2022 backtest uses the archived panel. Settings were selected using historical research, including observations within the evaluation period, and oversampled probabilities are uncalibrated. [Robustness audit and prospective validation protocol](docs/experiments/reference-robustness.md)

**Strategy follow-up.** The later [classification/regression strategy study](docs/experiments/signal-strategies/results.md) does not support replacing this research reference with regression, or replacing DCA with a validated trading system. The best development-selected regression policy underperformed DCA in evaluation; the largest regression evaluation ROI came from a retrospectively chosen policy with just two alerts.

#### Run the LightGBM reference backtest

```bash
python -m scripts.run_reference_backtest
```

Run from the repository root with the bundled `models/data/sp500.csv` and `models/reference/archived_features.csv`. The data downloader's SPY option writes ETF prices under `sp500.csv`, so keep the bundled index snapshot for reproduction.

The backtest evaluates all 492 signals from January 1982 through December 2022, with an expanding history starting in 1962 and a fresh fit every January. Both portfolios start from zero and are valued at the close on 2 January 2026. The historical 2005–2020 comparison documents the calendar of the earlier multi-horizon study. [Calendar and leakage audit](docs/experiments/reference-robustness.md#why-the-reference-uses-20052020)

| Signal period | Strategy | Contributed | Final wealth | Cumulative ROI | XIRR | Max drawdown |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1982–2022 | DCA | 49,200 | 611,109.68 | 1,142.09% | 9.07% | −56.78% |
| 1982–2022 | LightGBM | 49,200 | 560,286.17 | 1,038.79% | 8.79% | −56.78% |

Each invocation creates a fresh run folder under `models/backtest/reference/`. Use `--out-dir <directory>` to change the parent directory. A completed run contains a manifest.

| Output | Contents |
| --- | --- |
| `comparison.csv` | Paired capital, final wealth, ROI, XIRR and flow-adjusted maximum drawdown |
| `manifest.json` | Periods, model parameters, input hashes and library versions |
| `1982-2022/walk_forward_predictions.csv` | Monthly scores, alerts, label maturities and execution dates |
| `1982-2022/fold_audit.csv` and `1982-2022/classification.json` | Annual feature and label cutoffs, and predictive metrics |
| `1982-2022/dca_daily.csv` and `1982-2022/lightgbm_daily.csv` | Daily wealth, cash, contributions and drawdown |

---

### Explainable AI (XAI) via Tree SHAP

The final HistGB refit uses all labeled months from 1962 through 2020. Tree SHAP explains its class-1 log-odds. The pipeline checks that the baseline plus all feature contributions reproduces the model's raw output for every training row.

![HistGB Tree SHAP beeswarm](docs/images/setup_2567/shap_summary_cls.png)

[Global importance](docs/images/setup_2567/shap_importance_bar_cls.png) · [December 2020 training observation](docs/images/setup_2567/shap_last_prediction_cls.png)

## Quantitative Strategy Simulation & Benchmarking

Each account receives 100 units a month. Trades execute at the first closing price after the month-end decision. The long simulation uses DCA through 1981. Contributions end in December 2020 and the portfolio holds full equity from February 2021 until valuation on 2 January 2026. Cash earns zero interest.

| Contributions | Asset | Strategy | Final wealth | ROI | XIRR | Max drawdown |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1962–2020 | S&P 500 price | DCA | 2,405,703.40 | 3,297.89% | 8.27% | −56.78% |
| 1962–2020 | S&P 500 price | HistGB double signal | 3,033,122.61 | 4,184.07% | 8.75% | −56.78% |
| 1995–2020 | Adjusted SPY | DCA | 246,362.46 | 689.62% | 10.53% | −55.19% |
| 1995–2020 | Adjusted SPY | HistGB double signal | 306,365.33 | 881.94% | 11.57% | −55.19% |

The index comparison excludes dividends and fees. Adjusted SPY approximates reinvested dividends and charges 0.10% on each purchase or sale. Drawdown uses daily returns adjusted for external cash flows.

![S&P 500 portfolio value, ROI, drawdown and cash allocation](docs/images/setup_2567/investment_1962-2020.png)

![SPY portfolio comparison with transaction costs](docs/images/setup_2567/investment_1995-2020.png)

The double signal triggered four exits in the long simulation. The only SPY exit ran from 2 March to 1 April 2020, when adjusted SPY fell 19.89%. Removing that exit leaves the strategy tied with DCA in the SPY comparison. All nine months with both conditions met eventually had positive 48-month returns. [Portfolio results](docs/images/setup_2567/comparison.csv) · [Exit-by-exit sensitivity](docs/images/setup_2567/episodes.csv)

### Classification versus regression: alternative strategies

This follow-up uses the original study's feature definitions and 36-month target. It compares two LightGBM classifiers and 24 regressors (L1/L2 losses, with/without negative-return oversampling), two alert rules and 13 policies: delayed/partial purchases, waiting for a favorable signal, holding cash and rebalancing the entire portfolio. Including DCA, the table contains **677 comparisons**. Selection uses development signals from 1982–1999, valued by the end of 2004; evaluation signals remain 2005–2020, valued on 2 January 2026.

| Policy | Development advantage vs DCA | Evaluation ROI | Evaluation advantage vs DCA |
| --- | ---: | ---: | ---: |
| DCA | 0.00 pp | 332.01% | 0.00 pp |
| Existing classifier, delay flagged purchases 36 months | -30.78 pp | 351.58% | +19.57 pp |
| Regression selected on development, wait for favorable signal up to 36 months | +1.12 pp | 329.63% | -2.38 pp |
| Regression retrospective maximum, switch entire portfolio equity/cash | -35.41 pp | 360.78% | +28.77 pp |

**Decision:** retain the classifier as the research reference and DCA as the operational baseline in this comparison. Regression's 360.78% is a retrospective maximum, not a validated improvement: it failed in development and its evaluation advantage comes from two alerts in March–April 2012. The existing classifier's economic improvement is also concentrated in 2005–2008; starting contributions in 2009 gives -4.38 pp versus DCA. The study retained its original model.

The [results and policy table](docs/experiments/signal-strategies/results.md), [all combinations](docs/experiments/signal-strategies/all_combinations.csv) and [methodology](docs/experiments/signal-strategies/methodology.md) include XIRR, flow-adjusted drawdown, predictive metrics, costs and cohort checks. Reproduce with `python -m scripts.compare_signal_strategies`.

**Purchase sizing by class/probability.** A further [106 comparisons](docs/experiments/contribution-rules/results.md) test 1x/2x/3x class-based purchases, proportional probabilities and confidence bands. With the same 100/month saving budget, buying up to 200 on class 1 and zero on class 0, funded only from accumulated cash, reaches **348.02% ROI** versus DCA's 332.01%. It remains below the 36-month-delay reference's 351.58% and loses to DCA in development. With variable contributions, multiplying every purchase by 2 doubles capital and wealth but leaves ROI unchanged. A probability-threshold rule reaches 356.84% on its actual variable contributions, but only 247.83% under equal monthly funding with unused cash included. The study retained the historical benchmark. Reproduce with `python -m scripts.compare_contribution_rules`.

---

## Data Engineering Proof of Concept (PoC)

This optional lakehouse proof of concept runs independently of the forecasting pipeline. It uses synthetic events to demonstrate containerized ingestion with Kafka, Spark, Airflow, and MinIO.

### Streaming & Lakehouse Ingestion Pipeline

```mermaid
flowchart LR
    P[Python Synthetic Producers] -->|JSON Stream| K[Apache Kafka<br/>events topic]
    A[Apache Airflow<br/>DAG Orchestrator] -->|Triggers Batch Job| S[Apache Spark<br/>Bronze Ingestion]
    K -->|Consumes Window| S
    S -->|Writes Partitioned Parquet| B[(MinIO Lakehouse<br/>Bronze Layer)]
    B -. Planned .-> V[(Silver Layer<br/>Cleaned & Validated)]
    V -. Planned .-> G[(Gold Layer<br/>Feature Store & Analytics)]
    A --> PG[(PostgreSQL<br/>Airflow State)]
    Z[ZooKeeper] --> K
```

The PoC implements a Medallion-architecture ingestion pattern:

- **Streaming Event Ingestion (Apache Kafka):** Synthetic Python producers publish high-throughput JSON financial events to a partitioned Kafka topic.
- **Distributed Batch Processing (Apache Spark):** Spark batch consumers extract windowed event streams, enforce explicit schemas, generate calendar partitions (`year`, `month`, `day`, `hour`), and write partitioned Snappy-compressed Parquet datasets to S3 storage.
- **Workflow Orchestration (Apache Airflow):** Airflow DAGs (`lakehouse_pipeline.py`) coordinate execution windows, parameter injection, and Spark job submissions.
- **Object Storage (MinIO):** S3-compatible local lakehouse managing `s3a://bronze/`, `s3a://silver/`, and `s3a://gold/` storage buckets.

### Decoupled Architecture Rationale

Separating the research engine from the distributed lakehouse allows:
1. **Rapid Research Iteration:** Fast quantitative experimentation on curated historical macroeconomic time series without streaming overhead.
2. **Infrastructure Scalability:** A proven distributed ingestion blueprint (Kafka $\to$ Spark $\to$ MinIO) ready to scale into real-time tick/order-book data pipelines.
3. **Future Unification:** Clear roadmap path to bridge both systems via a centralized **Feature Store** (e.g., Feast) and automated Airflow MLOps training DAGs.

**Airflow DAG run history** (Figure 3.1, p. 26)

![Airflow interface showing the lakehouse pipeline DAG run history](docs/images/airflow_runs.png)

*Scheduled ingestion windows and recorded task outcomes make pipeline execution inspectable. This screenshot shows the thesis prototype's DAG run history.*

<details>
<summary>View distributed job execution and partitioned storage</summary>

**Spark cluster status** (Figure 3.4, p. 35)

![Spark master interface listing workers and completed applications](docs/images/spark_cluster.jpg)

*The Spark master lists two live workers and completed Kafka-to-Bronze batch applications.*

**MinIO Bronze storage** (Figure 3.5, p. 36)

![MinIO object browser displaying Parquet objects in the Bronze bucket](docs/images/minio_bronze.png)

*Snappy-compressed Parquet objects are organized under year, month, day, and hour partitions. These screenshots document the thesis prototype; the current PoC and ML research engine remain decoupled as described above.*

</details>

---

## Tech Stack

| Domain | Technology | Purpose |
| :--- | :--- | :--- |
| **Machine Learning** | `LightGBM`, `XGBoost`, `scikit-learn` | HistGradientBoosting and comparison estimators |
| **Model Explainability** | `SHAP` | Game-theoretic TreeExplainer for feature attribution |
| **Experiment Tracking & Model Registry** | `MLflow` | Execution history, metric comparison, model artifacts and optional model version registration |
| **Scientific Computing** | `scikit-learn`, `pandas`, `numpy`, `scipy` | Feature engineering, calibration metrics, array computation |
| **Data Visualization** | `matplotlib`, `seaborn` | High-resolution scorecards, calibration plots, equity curves |
| **Data Acquisition** | `yfinance`, `pandas_datareader`, `requests` | Historical market and macroeconomic data ingestion |
| **Workflow Orchestration**| `Apache Airflow` | DAG scheduling, task dependency management, and monitoring |
| **Distributed Computing** | `Apache Spark` (PySpark) | Large-scale event processing, schema enforcement, Parquet writes |
| **Event Streaming** | `Apache Kafka`, `ZooKeeper` | High-throughput streaming broker and distributed coordination |
| **Lakehouse Storage** | `MinIO` (S3 API) | Partitioned object storage for Medallion lakehouse layers |
| **Database & Metadata** | `PostgreSQL`, `SQLite` | Airflow metadata and local MLflow experiment/model registry metadata, respectively |
| **Containerization** | `Docker`, `Docker Compose` | Reproducible multi-service local infrastructure |

---

## Project Structure

```text
.
├── docs/images/                      # Setup 2567 figures and historical archive
├── models/                           # 🧠 PRIMARY ANALYTICAL & ML ENGINE
│   ├── src/                          # Core modular package
│   │   ├── config.py                 # Hyperparameters, horizons, feature lists & paths
│   │   ├── data_loader.py            # Financial data ingestion, cleaning & frequency resampling
│   │   ├── features.py               # Feature engineering, publication lags & target creation
│   │   ├── estimators.py             # Estimator configuration and model export
│   │   ├── setup_2567.py             # Fixed HistGB and double-signal evaluation
│   │   └── plots.py                  # Diagnostic plotting utilities
│   │
│   ├── data/                         # Bundled market & macroeconomic data files
│   ├── reference/                    # Archived feature snapshot
│   ├── backtest/reference/           # Local reference backtest outputs
│   ├── run_pipeline.py               # Default research pipeline
│   ├── get_data.py                   # Macroeconomic & financial data acquisition utility
│   └── README.md                     # Detailed ML engine technical documentation
│
├── scripts/
│   └── run_reference_backtest.py     # Historical LightGBM versus DCA backtest
│
├── tests/                            # 🧪 Automated Unit & Integration Tests
│   ├── test_config.py                # Path resolution and parameter tests
│   ├── test_data_loader.py           # Dataset integrity & presence tests
│   └── test_get_data.py              # Data acquisition tests
│
│   └── dags/
│       └── lakehouse_pipeline.py     # DAG scheduling Spark Bronze ingestion jobs
│
├── kafka/                            # ⚙️ DATA ENGINEERING PoC: Event Streaming
│   └── kafka_producer.py             # Synthetic streaming event generator
│
├── spark/                            # ⚙️ DATA ENGINEERING PoC: Distributed Processing
│   ├── spark_bronze.py               # Kafka-to-MinIO Bronze Parquet batch processing job
│   └── spark-defaults.conf           # Spark S3A / MinIO connector configuration
│
├── docker/                           # 🐳 Container Infrastructure
│   ├── docker-compose.yml            # Airflow, Spark, Kafka, MinIO & optional MLflow profile
│   ├── airflow/                      # Custom Airflow Docker image
│   └── producer/                     # Custom Kafka producer container
│
├── requirements.txt                  # Pinned production dependencies
├── requirements-dev.txt              # Testing and development dependencies
├── pyproject.toml                    # Standard PEP 517/621 package & tool configuration
├── .env.example                      # Template for environment variables
└── README.md                         # Main repository documentation
```

---

## How to Run

### 1. Forecasting Pipeline

The machine learning engine runs standalone with Python 3.10+:

```bash
# 1. Clone the repository
git clone https://github.com/Arqaen/financial-forecasting.git
cd financial-forecasting

# 2. Create and activate a virtual environment
python -m venv venv
# Linux/macOS:
source venv/bin/activate
# Windows PowerShell:
.\venv\Scripts\Activate.ps1

# 3. Install dependencies
python -m pip install -r requirements.txt

# Or install as editable package with development tools:
# python -m pip install -e ".[dev]"
```

#### Run the default pipeline

From the repository root, run the complete pipeline with the bundled data.

```bash
python -m models.run_pipeline
```

The default writes predictions, annual fold audits, daily portfolios, metrics, figures and the fitted `model/model.joblib` to `models/metrics/setup_2567/`. Use `--no-mlflow` for local files only. To refresh the published plots and summary tables, run

```bash
python -m models.run_pipeline --no-mlflow --publish-figures
```

The [gallery](docs/images/setup_2567/README.md) lists all figures. The [manifest](docs/images/setup_2567/manifest.json) records the data and figure hashes, parameters and library versions. The [model guide](models/README.md) describes the individual stages.

#### Load the fitted setup 2567 model

The final refit uses all labeled months from 1962 through 2020 for in-sample explanations. For out-of-sample results, use the annual walk-forward predictions.

Pass a monthly feature DataFrame built with the pipeline's publication lags. The metadata specifies the feature order and the class-0 risk threshold.

`python
import json
from pathlib import Path

import joblib


def predict_risk(frame):
    folder = Path('models/metrics/setup_2567/model')
    metadata = json.loads((folder / 'metadata.json').read_text(encoding='utf-8'))
    model = joblib.load(folder / 'model.joblib')
    probabilities = model.predict_proba(frame[metadata['features']])
    p0 = probabilities[:, metadata['classes'].index(0)]
    return p0, p0 > metadata['threshold']
`

The function returns the probability of a non-positive 48-month return and the risk alert for each month. The portfolio moves to cash when the alert coincides with a close below the ten-month moving average.

---

### 2. Data Engineering Infrastructure (PoC)

To run the containerized Kafka-Spark-Airflow-MinIO streaming lakehouse:

#### Prerequisites
- Docker Desktop with Docker Compose v2 (recommended: $\ge 8\text{ GB}$ RAM allocated).

```bash
# 1. Create local environment configuration
cp .env.example .env
# Windows PowerShell:
Copy-Item .env.example .env

# 2. Build and launch containers in background
docker compose -f docker/docker-compose.yml --env-file .env up --build -d
```

#### Service Endpoints

| Service | Endpoint | Purpose | Credentials (Default) |
| :--- | :--- | :--- | :--- |
| **Apache Airflow** | `http://localhost:8081` | Pipeline DAG Orchestration | `admin` / `admin` |
| **Apache Spark Master** | `http://localhost:8080` | Spark Cluster Status & Jobs | - |
| **MinIO Console** | `http://localhost:9001` | S3 Object Storage UI | `minioadmin` / (from `.env`) |
| **MinIO S3 API** | `http://localhost:9000` | S3-Compatible Storage Endpoint | (from `.env`) |
| **Apache Kafka** | `localhost:9092` | Event Broker Endpoint | - |

#### Manage Containers
```bash
# Check service status
docker compose -f docker/docker-compose.yml ps

# View live logs
docker compose -f docker/docker-compose.yml logs -f

# Stop services
docker compose -f docker/docker-compose.yml down
```

---

## Research Artifacts & Diagnostic Outputs

The [setup 2567 gallery](docs/images/setup_2567/README.md) contains the exploratory plots, annual forecasts, final ten-year review, portfolio comparisons and SHAP explanations. The [historical LightGBM gallery](docs/images/README.md) covers the earlier 36-month experiment.

---

## Roadmap

- [x] Publication lags for macroeconomic features and a comparison using archived releases.
- [x] Purged Walk-Forward Cross-Validation with temporal embargo.
- [x] HistGradientBoosting with annual feature selection and a fixed double signal.
- [x] Probabilistic evaluation with Brier score and log loss.
- [x] SHAP game-theoretic explainability suite.
- [x] MLflow experiment tracking, model artifacts and optional Model Registry.
- [x] Dockerized Kafka $\to$ Spark $\to$ MinIO Bronze lakehouse PoC.
- [ ] **Feature Store Integration:** Bridge the lakehouse and ML engine using Feast or Hopsworks.
- [ ] **Airflow MLOps DAGs:** Automate model retraining, data drift monitoring, and inference inside Airflow.
- [ ] **Silver/Gold Transformations:** Implement automated Spark cleaning, deduplication, and aggregation jobs.
- [ ] **Regime-Switching Strategy Overlay:** Incorporate volatility targeting and downside protection constraints into backtests.

---

## License & Disclaimer

This project is licensed under the [MIT License](LICENSE).

> [!CAUTION]
> **Financial Disclaimer:**
> This repository is developed solely for academic research, educational exploration, and portfolio demonstration. The models, forecasts, signals, and backtests presented herein do **not** constitute financial, investment, legal, or tax advice. Past simulated performance is no guarantee of future market returns.
