# Official 36-month LightGBM backtest and historical robustness audit

The official backtest evaluates every month from January 1982 through December
2022 using archived inputs. DCA leads on terminal wealth, cumulative ROI and
XIRR. The earlier hybrid experiment's advantage depended on the 2005–2008
episode and equity risk premium (ERP). Its 0.949 ROC-AUC describes that hybrid
experiment.

## Why the historical study used 2005–2020

<a id="why-the-reference-uses-20052020"></a>

The earlier reference inherited the multi-horizon study's calendar. That study
used 1982–1999 walk-forward predictions to select hyperparameters. The
last 60-month development outcome matured in December 2004, before the January
2005 test start. The four archived macro inputs already had coverage before that
start date. December 2020 was the last signal month whose 60-month outcome and
delayed purchase fit the shared 2 January 2026 valuation. At 36 months, the
December 2022 label matures at the December 2025 close and the corresponding
delayed purchase, if flagged, can execute on 2 January 2026. January 2023 would
require January 2026 prices for its label and February 2026 for its delayed buy.
[Multi-horizon methodology](multihorizon-grid/methodology.md#targets-and-chronological-protocol)

### Comparison of the previous paths

| Path | Walk-forward evaluation | Investment accounting | Input timing |
| --- | --- | --- | --- |
| Option 1, general pipeline (`models/run_pipeline.py`) | On the bundled dataset, its first annual fold starts in 1982 and the last full fold ends in 2022. | Monthly signal buys `2 ×` the base contribution on class 1 and contributes zero on class 0. DCA contributes once per month. The simulation uses the recorded monthly close. | The default coverage filter sees the whole prepared sample. Publication lags leave revised values and historical P/E in the panel. Same-close execution assumes the signal was available before the closing trade. |
| Option 2, selected hybrid (`scripts/train_selected_model.py`) | Expanding history from 1962, annual refits with calendar-based 36-month purges and a historically fitted threshold. Its published evaluation covers 2005–2020. | Both accounts contribute 100 per month, use next-session execution, and are valued on 2 January 2026. An alert delays that month's purchase by 36 months. | Feature eligibility stays within fitting. Revised observations fill archive gaps, and ERP uses historical P/E without release provenance. Its separate 1962–2020 fit supports the hybrid gallery. |
| Official reference | Annual folds and model settings from option 2, applied to the full 36-month calendar. | Option 2's contribution, execution and valuation rules. | Only archived observations from the decision date. The fitting and threshold blocks use labels that matured strictly before the fold opens. |

The general pipeline's row-count purge matches a calendar purge only when rows
have no monthly gaps. The official runner validates monthly price and decision
coverage and applies a calendar-based purge. The long-history feature sweep in
the workspace used a separate comparison with multiple feature sets, a later
valuation date, a fixed calibration window and 10 bp fees. The official comparison
uses the fixed settings and valuation of option 2.

### Official results and checks

The price and archive snapshots support every month of the evaluation. The
first fold uses 128 unsampled fitting rows from January 1962 through August
1972. Its latest threshold label matures on 31 December 1981, before the first
signal on 31 January 1982. The 20 years from the training start to the first
signal include the reserved validation and purge intervals. LightGBM uses the
same hyperparameters, seed, fitting-only oversampling and class-1 F1 threshold
rule as option 2. The last 20% of mature history is reserved for internal
validation, with an additional 36-month fit-to-validation gap. LightGBM is
configured for 100 boosting rounds without early stopping. The first validation
half is retained as a reserved block and the second half sets the threshold.

| Signal period | Strategy | Contributed | Final wealth | Cumulative ROI | XIRR | Max drawdown |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1982–2022 | DCA | 49,200 | 611,109.68 | 1,142.09% | 9.07% | −56.78% |
| 1982–2022 | LightGBM | 49,200 | 560,286.17 | 1,038.79% | 8.79% | −56.78% |

The 492 decisions include 71 unfavorable outcomes and 86 alerts, with class-0
AP of 0.112 versus a prevalence of 0.144. The 192 months from 2005–2020 already
form part of this evaluation. Each portfolio starts with zero holdings and
receives 100 at the first session after each signal month. Both use the S&P 500
price index, fractional purchases, zero fees and cash interest, and the same
terminal close. Dividends and taxes are excluded.

For each strategy the runner reconciles recorded contribution dates and amounts,
terminal cash, and final wealth derived independently from the contribution-level
buy prices. ROI is wealth divided by contributed capital minus one. XIRR uses
dated flows with the historical simulator's actual-days/365.25 convention.
Maximum drawdown uses a daily chain-linked value series adjusted for external
contributions. Integration tests check the expanding fits, label dates, threshold
decisions, execution dates, equal flows, XIRR, drawdown and repeat-run consistency.
The full suite passed 137 tests. Repeating the run produces identical signals
and metrics in a new folder.

The walk-forward fits avoid using future labels and revised macro observations
within a fold. Historical research informed the 36-month configuration and
hyperparameters, including the 1982–1999 development period and later strategy
comparisons. The evaluation is retrospective. Monthly labels share 35 months
of returns with adjacent labels, and oversampled probabilities are uncalibrated.

## Dependence between outcomes in the historical hybrid run

The 192 signals cover January 2005–December 2020. Class 0 means a non-positive
S&P 500 price return from month-end to 36 months later. Adjacent labels share
35 months of price changes. All 34 class-0 dates fall between September 2005 and
September 2008. Scoring every 36th month gives only five or six non-overlapping
return windows per starting offset, with zero to two class-0 windows. Those 36
offsets reuse the same market history.

| Signal cohort | Months | Class 0 | ROC-AUC | False alarms | Cumulative ROI vs DCA within cohort | Contribution to the full-sample ROI gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2005–2008 | 48 | 34 | 0.799 | 7 | +59.88 pp | +14.97 pp |
| 2009–2020 | 144 | 0 | Undefined | 5 | −2.27 pp | −1.70 pp |
| 2005–2020 | 192 | 34 | 0.949 | 12 | +13.27 pp | +13.27 pp |

Each cohort starts with zero holdings and uses the same terminal date. Its
contribution to the full result divides its incremental terminal wealth by
the **full** 19,200 of contributions. In the 1982–1999 development window the
reference AP₀ was 0.061 against class-0 prevalence of 0.079.

As a sensitivity check, 5,000 resamples for each block length (36, 48 and 60
months) draw contiguous circular blocks of paired, per-contribution payoffs.
Blocks preserve local dependence and can wrap from the last month to the first.
At 36 months, the 2.5th and 97.5th percentiles of the cumulative ROI gap were
−4.11 and +43.66 pp. Across block lengths, 24.2%–24.4% of draws had a
non-positive gap, and 7.7%–9.8% contained zero class-0 months. These are
descriptive resampling statistics from a single historical path. The audit
keeps the valuation date fixed and leaves model selection and fitting outside
the resampling.

## Point-in-time inputs

Publication lags approximate when revised series could first have been
available. The archive uses observations from vintages available at each
decision date. Its year-over-year features use both observations from the same
vintage. The archived credit spread uses the latest common BAA and AAA month
available on the decision date. The ERP still uses historical S&P 500 P/E
without release provenance. [ALFRED real-time data](https://fred.stlouisfed.org/docs/api/fred/alfred.html) · [Philadelphia Fed M2 vintages](https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/m2)

| Feature | Archived months in 1962–1981 (240) | 1982–1999 (216) | 2000–2004 (60) | 2005–2020 (192) | 2021–2022 (24) |
| --- | ---: | ---: | ---: | ---: | ---: |
| ERP | 0 | 0 | 0 | 0 | 0 |
| Credit spread | 0 | 37 | 60 | 191 | 24 |
| Unemployment change | 240 | 216 | 60 | 192 | 24 |
| M2 growth | 128 | 216 | 60 | 192 | 24 |
| Building permits growth | 0 | 5 | 60 | 192 | 24 |

The [bundled archive](../../models/reference/archived_features.csv) has all four
macro inputs from August 1999 onward except for the credit spread in February
2017. There is no archived version of ERP anywhere in 1982–2022, so even the
2005–2020 hybrid result depends on inputs without documented publication dates.

The official run leaves missing values as missing. A candidate needs at least 60
nonmissing observations and more than one distinct value in the unsampled fitting
block. Unemployment first qualifies in 1982, M2 in 1987, credit in 2019 and permits
in 2022. The full bundled
snapshot was rebuilt from the companion study's archived raw sources and matched
all 756 decision rows and 11 value and provenance columns. The snapshot records
observation months and source identifiers. The raw vintage archives underpin
the availability dates, and individual intraday publication timestamps are absent.

The historical sensitivity audit refits the same classifier on the original
folds and measures how its results change with the input panel.

| Inputs | Development AP₀ | 2005–2020 AP₀ | 2005–2020 ROC-AUC | Class-0 hits / 34 | False alarms | Cumulative ROI vs DCA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hybrid reference with ERP | 0.061 | 0.765 | 0.949 | 16 | 12 | +13.27 pp |
| Hybrid excluding ERP | 0.141 | 0.167 | 0.427 | 27 | 58 | −3.27 pp |
| Archived observations only | 0.080 | 0.160 | 0.316 | 0 | 16 | −4.45 pp |

The ERP exclusion shows how much the result depends on that input under this
model and calendar. The archive-only run also changes feature availability and
missingness in fitting, so its difference combines those effects with vintage
substitution. Confirming the five-feature model requires a dated P/E or
earnings archive with point-in-time index membership and a documented release
calendar.

## Investment results

In the historical hybrid experiment, each policy receives 100 at the next trading
session after each signal. DCA buys immediately. The signal policy defers flagged contributions for 36 months
and keeps existing holdings. Both portfolios use the same valuation date,
2 January 2026. Fees are proportional to executed purchases with fractional
shares and no terminal sale. The 2% cash scenario is hypothetical, with
interest retained as cash. The simulation excludes taxes.

| Execution series | Cost per purchase | Cash yield | Signal / DCA XIRR | Signal / DCA max drawdown | Cumulative ROI vs DCA |
| --- | ---: | ---: | ---: | ---: | ---: |
| S&P 500 price index | 0 bp | 0% | 11.20% / 10.98% | −38.53% / −56.78% | +13.27 pp |
| S&P 500 price index | 25 bp | 0% | 11.18% / 10.96% | −38.62% / −56.83% | +13.24 pp |
| S&P 500 price index | 10 bp | 2% | 11.21% / 10.97% | −36.72% / −56.80% | +14.46 pp |
| SPY adjusted close | 0 bp | 0% | 13.02% / 12.86% | −37.53% / −55.19% | +12.34 pp |
| SPY adjusted close | 25 bp | 0% | 13.00% / 12.84% | −37.63% / −55.24% | +12.31 pp |
| SPY adjusted close | 10 bp | 2% | 13.03% / 12.85% | −35.74% / −55.21% | +13.53 pp |

SPY adjusted closes approximate reinvested distributions and the ETF's realized
tracking of the index. This sensitivity holds the original price-index labels
and signals fixed. With zero fees and cash yield, the SPY result amounts to
**+0.16 pp annualized XIRR** and **−0.22 pp annualized time-weighted return**
versus DCA. Starting SPY contributions in 2009 gives **−2.98 pp cumulative
ROI** versus DCA. [SPY fund documentation](https://www.ssga.com/us/en/intermediary/etfs/state-street-spdr-sp-500-etf-trust-spy) · [S&P index return definitions](https://www.spglobal.com/spdji/en/methodology/article/index-mathematics-methodology/)

## Prospective validation protocol

1. Before the first new signal, record a dated commit and a manifest for a single
   primary candidate. Freeze the feature definitions and sources, LightGBM
   parameters, fitting window, oversampling seed, threshold rule, costs and
   purchase policy. Fix the evaluation end date and treatment of missing inputs
   before seeing results. Retain DCA as the investment benchmark and use the
   matured training prevalence as a probability baseline.
2. Store a timestamped snapshot at each month-end. For every observation retain
   its reference month, actual release or vintage timestamp, source and data
   hash. Select the values available by the decision cutoff, including both
   yearly comparison observations from that vintage. Use dated earnings and
   Treasury yields for ERP. If suitable earnings vintages are unavailable,
   freeze a separately specified archive-only candidate before starting.
3. Commit the score, alert, model hash, data snapshot hash and decision time
   before the next-session execution. Follow the frozen refit rule using only
   labels already mature at the time. Keep original forecasts when data are
   revised. Mark missed signals and apply the prespecified fallback equally
   throughout the evaluation.
4. Score forecasts once their 36-month labels mature. At the prespecified
   end, report class-0 AP against prevalence, Brier against the probability
   baseline, and results by distinct episode. Report undefined metrics where
   only one class occurs. Report net XIRR, time-weighted return, terminal
   wealth and flow-adjusted drawdown against DCA with identical contributions
   and execution assumptions. A calendar with too few distinct adverse
   episodes gives inconclusive evidence even if the monthly row count is large.
   The first month-end forecast made after freezing needs a further 36 months
   to mature.

## Reproduce

Run from the repository root with the project dependencies installed.

```bash
python -m scripts.run_reference_backtest
python -m pytest
```

Each official run writes its results to a new folder under
`models/backtest/reference/`. The manifest and CSVs identify the sources, folds, trades and
portfolio histories. [Output inventory](../../README.md#run-the-lightgbm-reference-backtest)

The historical sensitivity audit reads the committed hybrid predictions and
prints its results to the terminal.

```bash
python -m scripts.audit_reference_robustness
```

To include the historical SPY sensitivity, save daily adjusted closes with US market dates.
The historical run used these dates and the report records the input SHA-256
hashes. [Yahoo Finance SPY historical data](https://finance.yahoo.com/quote/SPY/history/)

```python
from pathlib import Path

import yfinance as yf

out = Path("models/metrics/spy_adjusted_2005_2026.csv")
out.parent.mkdir(parents=True, exist_ok=True)
spy = yf.download(
    "SPY", start="2005-01-01", end="2026-01-03", auto_adjust=False, multi_level_index=False
)
spy[["Adj Close"]].to_csv(out, index_label="Date")
```

```bash
python -m scripts.audit_reference_robustness --spy-csv models/metrics/spy_adjusted_2005_2026.csv
```
