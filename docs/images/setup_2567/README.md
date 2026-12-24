# Setup 2567 · HistGradientBoosting and the double signal

The 48-month classifier runs on annual expanding windows. The portfolio switches to cash when the estimated probability of a non-positive return exceeds 50% and the S&P 500 closes below its ten-month average.

[Main results](../../../README.md#quantitative-strategy-simulation--benchmarking) · [Run instructions](../../../README.md#run-the-default-pipeline) · [Inputs and figure hashes](manifest.json)

## Portfolio comparisons

Each strategy receives 100 units monthly through December 2020. All accounts are valued on 2 January 2026. The risk tables use monthly returns. The portfolio charts show daily drawdowns adjusted for contributions.

| Contributions | Asset | Trading costs | Portfolio charts | Risk summary |
| --- | --- | ---: | --- | --- |
| 1962-2020 | S&P 500 price index | 0 | [Wealth, ROI, drawdown and cash](investment_1962-2020.png) | [Monthly risk](risk_metrics_1962-2020.png) |
| 1995-2020 | Adjusted SPY | 0.10% | [Wealth, ROI, drawdown and cash](investment_1995-2020.png) | [Monthly risk](risk_metrics_1995-2020.png) |
| 2011-2020 | Adjusted SPY | 0.10% | [Wealth, ROI, drawdown and cash](investment_2011-2020.png) | [Monthly risk](risk_metrics_2011-2020.png) |

[Main portfolio scorecard](investment_scorecard.png) · [Portfolio metrics](comparison.csv) · [Exit sensitivity](episodes.csv)

The 1995–2020 SPY account made one exit. It sold on 2 March 2020 and bought back on 1 April 2020. Removing that episode eliminates the historical advantage over DCA.

## Out-of-sample diagnostics

The 1982–2020 evaluation contains 468 monthly predictions from 39 fits. The final ten-year review uses the last 120 predictions from those same fits. The realized 48-month returns in 2011–2020 were all positive. The corresponding plots mark undefined discrimination metrics and blank cells indicate unavailable statistics.

[Annual fit audit](fold_audit.csv) · [Full scorecard](scorecard.csv) · [Final ten-year scorecard](rollout_scorecard.csv)

| Diagnostic | 1982–2020 | 2011–2020 |
| --- | --- | --- |
| Monthly classes and prices | [Full period](walk_forward_classification.png) | [Final decade](rollout_classification.png) |
| Risk and equity exposure | [Full period](walk_forward_double_signal.png) | [Final decade](rollout_double_signal.png) |
| Class-0 ROC and precision–recall | [Full period](walk_forward_roc_pr.png) | [Final decade](rollout_roc_pr.png) |
| Confusion matrix at 0.50 | [Full period](walk_forward_confusion_matrix.png) | [Final decade](rollout_confusion_matrix.png) |
| Threshold comparison | [Full period](walk_forward_confusion_matrix_thresholds.png) | [Final decade](rollout_confusion_matrix_thresholds.png) |
| Pooled metrics | [Full period](walk_forward_metrics_scorecard.png) | [Final decade](rollout_metrics_scorecard.png) |
| Past prevalence benchmark | [Full period](walk_forward_baselines_scorecard.png) | [Final decade](rollout_baselines_scorecard.png) |
| Class-0 ranking | [Full period](walk_forward_ranking_metrics.png) | [Final decade](rollout_ranking_metrics.png) |
| Calibration curve | [Full period](walk_forward_calibration.png) | [Final decade](rollout_calibration.png) |
| Calibration error and Brier decomposition | [Full period](walk_forward_calibration_hard_metrics.png) | [Final decade](rollout_calibration_hard_metrics.png) |
| Calibration by decile | [Full period](walk_forward_calibration_deciles_table.png) | [Final decade](rollout_calibration_deciles_table.png) |
| Predicted and observed rates | [Full period](walk_forward_metrics_by_decile.png) | [Final decade](rollout_metrics_by_decile.png) |
| Positive return frequency by decile | [Full period](walk_forward_decile_accuracy.png) | [Final decade](rollout_decile_accuracy.png) |
| Probability distribution by class | [Full period](walk_forward_proba_hist_by_class.png) | [Final decade](rollout_proba_hist_by_class.png) |
| Cumulative gains for class 1 | [Full period](walk_forward_cumulative_gains.png) | [Final decade](rollout_cumulative_gains.png) |
| Rolling log loss | [Full period](walk_forward_rolling_logloss.png) | [Final decade](rollout_rolling_logloss.png) |
| Rolling Brier score | [Full period](walk_forward_rolling_brier.png) | [Final decade](rollout_rolling_brier.png) |
| Performance by market trend | [Full period](walk_forward_regime_performance.png) | [Final decade](rollout_regime_performance.png) |
| Exposure changes and holding periods | [Full period](walk_forward_turnover_signal_stability.png) | [Final decade](rollout_turnover_signal_stability.png) |

## Feature selection and full-history refit

The feature frequency chart covers the annual fits. The exploratory correlations and SHAP explanations use the full 1962–2020 refit. Positive SHAP contributions increase the log-odds of a positive 48-month return. The waterfall explains the last labeled training row, December 2020.

- [Feature frequency by annual fit](feature_selection_frequency.png)
- [Pearson correlation matrix](correlation_heatmap.png)
- [Spearman rank correlations](spearman_rank_corr.png)
- [Forward log returns](return_dist.png)
- [SHAP beeswarm](shap_summary_cls.png)
- [Mean absolute SHAP values](shap_importance_bar_cls.png)
- [Local SHAP waterfall](shap_last_prediction_cls.png)

### SHAP dependence by feature

- [BAMLC0A0CM](shap_dependence_cls_BAMLC0A0CM.png)
- [DFII10](shap_dependence_cls_DFII10.png)
- [HOUST](shap_dependence_cls_HOUST.png)
- [T10Y2Y](shap_dependence_cls_T10Y2Y.png)
- [T10Y3M](shap_dependence_cls_T10Y3M.png)
- [T10YIE](shap_dependence_cls_T10YIE.png)
- [TOTALSA](shap_dependence_cls_TOTALSA.png)
- [real_rate](shap_dependence_cls_real_rate.png)

[In-sample diagnostics](final_fit_diagnostics.csv) · [Historical LightGBM gallery](../README.md)
