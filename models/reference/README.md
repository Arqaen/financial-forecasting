# Archived feature snapshot

`archived_features.csv` is the snapshot used in the multi-horizon model comparison,
copied byte-for-byte from the companion study's `fuentes/variables_pit.csv`.
Observation-date and source columns are preserved. The verification report records
its SHA-256 checksum.

The official command `python -m scripts.run_reference_backtest` uses only this
snapshot for model inputs. Archive gaps remain missing. The historical hybrid
panel filled those gaps with lagged revised values and calculated equity risk
premium from historical P/E and DGS10. ERP is excluded from the official run
because the P/E series lacks archived release dates. [Coverage and results](../../docs/experiments/reference-robustness.md#point-in-time-inputs)

Run `python -m scripts.train_selected_model` from the repository root to rebuild
the historical hybrid experiment and its 1962–2020 refit.
See the [main README](../../README.md#selected-model-and-experiments) for the choice
of model, economic accounting and outstanding limitations.


## Adjusted SPY snapshot

`spy_adjusted.csv` is the adjusted ETF series from the historical backtest dated 21 November 2026. The original snapshot covers 29 January 1993 through 20 November 2026. Setup 2567 uses only the prices through 2 January 2026 for the portfolio comparison. The model and trend indicator use the S&P 500 price index. The snapshot matches the source manifest SHA-256 `53707fc8f3b28b211e1874ba7baff68834f069c1e9e5597703ac533ed69ce51a`.
