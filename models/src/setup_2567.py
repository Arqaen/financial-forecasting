"""Reproduce the fixed HistGradientBoosting setup 2567 from the DCA atlas."""

import hashlib
import json
import shutil
from importlib.metadata import version
from warnings import catch_warnings, filterwarnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from models.src import plots
from models.src.config import DATA_DIR, MODELS_DIR, PIPELINE_DEFAULT_HORIZON
from models.src.estimators import build_classifier, model_parameters
from models.src.explainability import train_final_model_and_explain
from models.src.features import create_targets
from models.src.metrics import (
    binary_logloss,
    brier_decomposition,
    compute_calibration_deciles_table,
    compute_exposure_turnover,
    compute_return_risk_metrics,
    compute_signal_stability_metrics,
    compute_spearman_rank_corr,
    confusion_matrix_by_thresholds,
    correlation_report,
    expected_calibration_error,
)
from models.src.walk_forward import mature_index
from scripts.compare_full_grid import (
    make_folds,
    metrics,
    predict_fold,
    prepare_grid_values,
    select_features,
)
from scripts.compare_portfolio_policies import episode_check, trend
from scripts.compare_signal_strategies import simulate
from scripts.run_reference_backtest import ARCHIVED_FEATURES, load_reference_inputs

SETUP_ID = 2567
HORIZON = PIPELINE_DEFAULT_HORIZON
MODEL = "hist_gb"
FEATURE_POLICY = "selected8"
TRAIN_START = "1962-01-31"
SIGNAL_START = "1982-01-31"
LAST_SIGNAL = "2020-12-31"
TERMINAL = pd.Timestamp("2026-01-02")
RISK_THRESHOLD = 0.5
SPY_PATH = MODELS_DIR / "reference/spy_adjusted.csv"
OUTPUT = MODELS_DIR / "metrics/setup_2567"
GALLERY = MODELS_DIR.parent / "docs/images/setup_2567"
CALENDAR = pd.date_range(TRAIN_START, LAST_SIGNAL, freq="ME")


def load_setup_inputs(raw):
    close, _, _ = load_reference_inputs(pd.Timestamp("2022-12-31"))
    monthly = close.resample("ME").last().loc[:"2025-12"]
    target_data = create_targets(monthly.to_frame(), HORIZON).loc[TRAIN_START:LAST_SIGNAL]
    target = target_data.target.astype(int)
    if not target.index.equals(CALENDAR):
        raise ValueError("The fixed evaluation requires all months from 1962 through 2020.")
    archived = pd.read_csv(ARCHIVED_FEATURES, index_col="fecha", parse_dates=True)
    # This preserves the level-based candidate list used by the corrected ERP grid.
    values = prepare_grid_values(raw, archived, HORIZON, historical_levels=True).loc[CALENDAR]
    spy = pd.read_csv(SPY_PATH, index_col="date", parse_dates=True).price.loc[:TERMINAL]
    if not spy.index.is_unique or not spy.index.is_monotonic_increasing or not spy.gt(0).all():
        raise ValueError("Invalid adjusted SPY price snapshot.")
    if not spy.loc["1995":].index.equals(close.loc["1995":TERMINAL].index):
        raise ValueError("The index and adjusted ETF must share the evaluation sessions.")
    return close, spy, values, target, target_data


def walk_forward(values, target, close):
    """Recreate the legacy purged fitting blocks for every year, including 2000–04."""
    folds, audit = make_folds(values, target, HORIZON, FEATURE_POLICY, years=range(1982, 2021))
    template = build_classifier(MODEL, **model_parameters(MODEL))
    with threadpool_limits(limits=1):
        predictions = [predict_fold(template, {}, MODEL, fold, False)[0] for fold in folds]
    frame = pd.concat(predictions).rename(columns={"alert": "legacy_f1_alert"}).rename_axis("date")
    frame["alert"] = frame.p0.gt(RISK_THRESHOLD)
    frame["below_ma10"] = trend(close, frame.index)
    frame["exit"] = frame.alert & frame.below_ma10
    frame["exposure"] = (~frame.exit).astype(float)
    frame["label_end"] = frame.index + pd.offsets.MonthEnd(HORIZON)
    for year in range(1982, 2021):
        origin = pd.Timestamp(year, 1, 31)
        frame.loc[str(year), "baseline_p0"] = (
            target.loc[mature_index(target.index, HORIZON, origin)].eq(0).mean()
        )
    assert frame.index.equals(pd.date_range(SIGNAL_START, LAST_SIGNAL, freq="ME"))
    audit = pd.DataFrame(audit)
    assert (audit.fit_label_end < audit.origin).all()
    assert (audit.threshold_label_end < audit.origin).all()
    return frame, audit


def portfolio_signals(frame, close, start):
    dates = CALENDAR[CALENDAR >= start]
    risk = frame.p0.reindex(dates)
    below = trend(close, dates)
    active = risk.gt(RISK_THRESHOLD) & below
    return pd.DataFrame(
        {"p0": risk, "below_ma10": below, "alert": active, "exposure": (~active).astype(float)},
        index=dates,
    )


def save_figure(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def classification_figures(frame, target_data, directory, label, prefix):
    title = f"Setup 2567 · HistGradientBoosting · 48m · {label}"
    data = frame.assign(proba_up=1 - frame.p0, pred=(~frame.alert).astype(int))
    data["close_t"] = target_data.Close.loc[data.index]
    data["close_t_plus_h"] = target_data.close_fwd.loc[data.index]
    data = data.reset_index()
    plots.plot_classification_timeline(
        data,
        out_path=directory / f"{prefix}_classification.png",
        title=title + " | monthly out-of-sample classes",
    )
    adverse = data.assign(adverse=data.actual.eq(0).astype(int))
    plots.plot_roc_pr_wf(
        adverse,
        actual_col="adverse",
        proba_col="p0",
        out_path=directory / f"{prefix}_roc_pr.png",
        title=title + " | class 0",
    )
    for fn, name, subtitle in [
        (plots.plot_calibration_curve_wf, "calibration", "P(up) calibration"),
        (plots.plot_proba_hist_by_class, "proba_hist_by_class", "P(up) by realized class"),
        (plots.plot_metrics_by_proba_bin, "metrics_by_decile", "Probability deciles"),
        (plots.plot_cumulative_gains_wf, "cumulative_gains", "Cumulative gains (class 1)"),
        (plots.plot_rolling_logloss_wf, "rolling_logloss", "Rolling 36-month log loss"),
        (plots.plot_rolling_brier_wf, "rolling_brier", "Rolling 36-month Brier score"),
    ]:
        fn(data, out_path=directory / f"{prefix}_{name}.png", title=title + " | " + subtitle)
    plots.plot_confusion_matrix_heatmap(
        data.actual,
        data.pred.to_numpy(),
        out_path=directory / f"{prefix}_confusion_matrix.png",
        title=f"Setup 2567 | {label}\nFixed 0.5 probability threshold",
    )
    if frame.actual.eq(0).any():
        scores = metrics(frame)
    else:
        # A single-class window has no adverse events to rank.
        with catch_warnings():
            filterwarnings("ignore", message="No positive class found in y_true.*")
            scores = metrics(frame)
        for key in ["AP0", "AP0_lift", "recall0", "recall24"]:
            scores[key] = np.nan
    plots.save_table_figure(
        pd.Series(scores, name="OOS").to_frame(),
        out_path=directory / f"{prefix}_metrics_scorecard.png",
        title=title + " | pooled metrics",
    )
    actual_zero = frame.actual.eq(0).astype(int).to_numpy()
    baseline = frame.baseline_p0.to_numpy()
    baseline_metrics = pd.DataFrame(
        {
            "HistGB": [scores["logloss"], scores["brier"]],
            "Past prevalence": [
                binary_logloss(actual_zero, baseline),
                float(np.mean((actual_zero - baseline) ** 2)),
            ],
        },
        index=["Log loss", "Brier"],
    )
    plots.save_table_figure(
        baseline_metrics,
        out_path=directory / f"{prefix}_baselines_scorecard.png",
        title=f"Setup 2567 | {label} | OOS model vs past prevalence",
    )
    calibration = {}
    for name, probability in [("HistGB", frame.p0.to_numpy()), ("Past prevalence", baseline)]:
        calibration[name] = {
            "ECE": expected_calibration_error(actual_zero, probability),
            **brier_decomposition(actual_zero, probability),
        }
    plots.save_table_figure(
        pd.DataFrame(calibration),
        out_path=directory / f"{prefix}_calibration_hard_metrics.png",
        title=f"Setup 2567 | {label} | class-0 calibration",
    )
    plots.save_table_figure(
        compute_calibration_deciles_table(data),
        out_path=directory / f"{prefix}_calibration_deciles_table.png",
        title=f"Setup 2567 | {label} | P(up) deciles",
    )
    plots.save_table_figure(
        confusion_matrix_by_thresholds(actual_zero, frame.p0.to_numpy()),
        out_path=directory / f"{prefix}_confusion_matrix_thresholds.png",
        title=f"Setup 2567 | {label} | class-0 thresholds",
    )
    ranking = pd.Series(
        {k: scores[k] for k in ["AP0", "prevalence0", "AP0_lift", "precision24", "recall24"]},
        name="OOS",
    )
    plots.save_table_figure(
        ranking.to_frame(),
        out_path=directory / f"{prefix}_ranking_metrics.png",
        title=f"Setup 2567 | {label} | class-0 ranking",
    )
    stability = pd.Series(
        {
            **compute_signal_stability_metrics(frame.exposure),
            **compute_exposure_turnover(frame.exposure),
        },
        name="Double signal",
    )
    plots.save_table_figure(
        stability.to_frame(),
        out_path=directory / f"{prefix}_turnover_signal_stability.png",
        title=f"Setup 2567 | {label} | requested equity exposure",
    )
    regimes = frame.below_ma10.map({True: "Below MA10", False: "At/above MA10"})
    plots.plot_regime_performance_wf(
        data,
        out_path=directory / f"{prefix}_regime_performance.png",
        title=f"Setup 2567 | {label} | market trend regimes",
        regime_series=regimes,
    )
    deciles = data.groupby(
        pd.qcut(data.proba_up, 10, duplicates="drop", labels=False)
    ).actual.mean()
    plots.plot_decile_accuracy(
        deciles,
        out_path=directory / f"{prefix}_decile_accuracy.png",
        title=f"Setup 2567 | {label} | positive return frequency by P(up)",
    )
    risk_fig, axes = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
    axes[0].plot(frame.index, frame.p0, color="#176D9B", label="P(non-positive 48m return)")
    axes[0].axhline(RISK_THRESHOLD, color="#BF7B29", ls="--", label="Risk threshold 0.50")
    axes[0].scatter(frame.index[frame.alert], frame.p0[frame.alert], s=11, color="#BF7B29")
    axes[0].scatter(
        frame.index[frame.exit], frame.p0[frame.exit], s=40, color="#AA3342", label="Double signal"
    )
    axes[0].set(ylim=(0, 1.03), ylabel="Probability")
    axes[0].legend(loc="upper left", ncol=3, fontsize=9)
    axes[1].step(frame.index, frame.exposure * 100, where="post", color="#176D9B")
    axes[1].fill_between(frame.index, 0, frame.exposure * 100, step="post", alpha=0.13)
    axes[1].set(ylabel="Equity target (%)", ylim=(-5, 105))
    for ax in axes:
        ax.grid(alpha=0.2)
    risk_fig.suptitle(title + " | risk and requested equity exposure")
    save_figure(risk_fig, directory / f"{prefix}_double_signal.png")
    return scores


def evaluate_portfolios(frame, close, spy, directory, tracker, *, rollout=False):
    cases = (
        [("2011-2020", "SPY adjusted", "2011-01-31", spy, 10)]
        if rollout
        else [
            ("1962-2020", "S&P 500 price", TRAIN_START, close, 0),
            ("1995-2020", "SPY adjusted", "1995-01-31", spy, 10),
        ]
    )
    summary, episodes = [], []
    for period, asset, start, prices, fee in cases:
        signals = portfolio_signals(frame, close, start)
        signals.to_csv(directory / f"signals_{period}.csv", index_label="date")
        portfolios = {}
        for rule, policy in [("DCA", "dca"), ("HistGB double signal", "rebalance_scaled")]:
            result, ledger = simulate(signals, prices, policy, TERMINAL, fee_bps=fee)
            assert result["contributed"] == 100 * len(signals)
            portfolios[rule] = ledger
            summary.append(dict(period=period, asset=asset, fee_bps=fee, strategy=rule, **result))
            slug = "dca" if rule == "DCA" else "double_signal"
            ledger.to_csv(directory / f"{slug}_{period}_daily.csv", index_label="date")
            tracker.log_metrics({f"{period}.{slug}.{k}": v for k, v in result.items()})
            if rule != "DCA":
                for episode in episode_check(
                    signals.exposure.to_numpy(), signals.index, prices, fee, result["roi_pct"]
                ):
                    episodes.append(dict(period=period, **episode))
        fig, axes = plt.subplots(2, 2, figsize=(13, 7.5), sharex=True)
        for (rule, ledger), color in zip(portfolios.items(), ["#667A8B", "#137C71"]):
            axes[0, 0].plot(ledger.index, ledger.wealth, label=rule, color=color)
            axes[0, 1].plot(
                ledger.index, 100 * (ledger.wealth / ledger.contributed - 1), color=color
            )
            axes[1, 0].plot(ledger.index, ledger.drawdown_pct, color=color)
            axes[1, 1].plot(ledger.index, 100 * ledger.cash / ledger.wealth, color=color)
        axes[0, 0].set(title="Portfolio value", ylabel="Units")
        axes[0, 0].set_yscale("log")
        axes[0, 0].legend(loc="upper left")
        axes[0, 1].set(title="Cumulative ROI", ylabel="%")
        axes[1, 0].set(title="Flow-adjusted drawdown", ylabel="%")
        axes[1, 1].set(title="Cash share of portfolio", ylabel="%", ylim=(-3, 103))
        for ax in axes.flat:
            ax.grid(alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
        fig.suptitle(
            f"Setup 2567 vs DCA | {asset} | contributions {period}\n"
            f"100 per month · {fee} bp per trade · valued 2 Jan 2026"
        )
        save_figure(fig, directory / f"investment_{period}.png")
        risk = {
            rule: compute_return_risk_metrics(
                ledger.nav.resample("ME").last().pct_change().dropna().to_numpy()
            )
            for rule, ledger in portfolios.items()
        }
        plots.save_table_figure(
            pd.DataFrame(risk).loc[["cagr", "ann_vol", "sharpe", "max_drawdown"]],
            out_path=directory / f"risk_metrics_{period}.png",
            title=f"Setup 2567 | monthly flow-adjusted risk | {asset} {period}",
        )
    table = pd.DataFrame(summary)
    table.to_csv(
        directory / ("rollout_comparison.csv" if rollout else "comparison.csv"), index=False
    )
    pd.DataFrame(episodes).to_csv(
        directory / ("rollout_episodes.csv" if rollout else "episodes.csv"), index=False
    )
    if not rollout:
        report = table[["wealth", "roi_pct", "xirr_pct", "max_drawdown_pct"]].copy()
        report.index = (
            table.period + " | " + table.strategy.replace("HistGB double signal", "HistGB")
        )
        report.columns = ["Final wealth", "ROI (%)", "XIRR (%)", "Max DD (%)"]
        plots.save_table_figure(
            report,
            out_path=directory / "investment_scorecard.png",
            title="Setup 2567 vs DCA | common contributions",
            float_fmt="{:,.2f}",
        )
    print(
        table[
            ["period", "strategy", "wealth", "roi_pct", "xirr_pct", "max_drawdown_pct"]
        ].to_string(index=False),
        flush=True,
    )


def run_setup(raw, directory, stage, tracker):
    directory.mkdir(parents=True, exist_ok=True)
    close, spy, values, target, target_data = load_setup_inputs(raw)
    full_features = select_features(values, target, FEATURE_POLICY)
    full_data = values.join(target_data[["target", "target_reg"]])
    tracker.log_dataset(full_data, list(values.columns))
    parameters = model_parameters(MODEL)
    with threadpool_limits(limits=1):
        if stage in ("all", "eda"):
            with tracker.stage("eda", directory):
                plots.plot_correlation_heatmap(
                    correlation_report(full_data, full_features + ["target"]),
                    out_path=directory / "correlation_heatmap.png",
                    title="Full-history selected features | Pearson",
                )
                plots.plot_spearman_rank_corr_bar(
                    compute_spearman_rank_corr(full_data, full_features, target_col="target"),
                    out_path=directory / "spearman_rank_corr.png",
                    title="Full-history Spearman rank correlation",
                )
                plots.plot_target_distribution(
                    full_data.target_reg,
                    out_path=directory / "return_dist.png",
                    title="48-month forward log returns, 1962–2020",
                )
        if stage in ("all", "walk-forward", "rollout"):
            frame, audit = walk_forward(values, target, close)
            if stage in ("all", "walk-forward"):
                with tracker.stage("walk-forward", directory):
                    frame.to_csv(directory / "walk_forward_predictions.csv")
                    audit.to_csv(directory / "fold_audit.csv", index=False)
                    scores = classification_figures(
                        frame, target_data, directory, "1982–2020", "walk_forward"
                    )
                    pd.Series(scores, name="value").to_csv(directory / "scorecard.csv")
                    tracker.log_metrics(scores)
                    counts = (
                        pd.Series([c for row in audit["columns"] for c in json.loads(row)])
                        .value_counts()
                        .sort_values()
                    )
                    fig, ax = plt.subplots(figsize=(9, max(4, 0.26 * len(counts))))
                    ax.barh(counts.index, counts, color="#176D9B")
                    ax.set(
                        xlabel="Annual fitting windows",
                        title="Feature selection frequency | 39 past-only folds",
                    )
                    ax.grid(axis="x", alpha=0.2)
                    save_figure(fig, directory / "feature_selection_frequency.png")
                    counts.to_csv(directory / "feature_selection_frequency.csv", header=["folds"])
                    evaluate_portfolios(frame, close, spy, directory, tracker)
            if stage in ("all", "rollout"):
                with tracker.stage("rollout", directory):
                    recent = frame.loc["2011":"2020"]
                    recent.to_csv(directory / "rollout_predictions.csv")
                    scores = classification_figures(
                        recent, target_data, directory, "2011–2020", "rollout"
                    )
                    pd.Series(scores, name="value").to_csv(directory / "rollout_scorecard.csv")
                    tracker.log_metrics(scores)
                    evaluate_portfolios(recent, close, spy, directory, tracker, rollout=True)
        if stage in ("all", "explain"):
            with tracker.stage("explain", directory):
                model, _, diagnostics = train_final_model_and_explain(
                    full_data,
                    full_features,
                    horizon=HORIZON,
                    oversampling=False,
                    model_name=MODEL,
                    top_shap_features=full_features,
                    out_dir=directory,
                )
                tracker.log_metrics(diagnostics)
                tracker.log_model(model, full_data[full_features].head())
                metadata_path = directory / "model/metadata.json"
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                metadata.update(
                    setup_id=SETUP_ID,
                    feature_policy=FEATURE_POLICY,
                    panel="hybrid",
                    historical_levels=True,
                    threshold=RISK_THRESHOLD,
                    threshold_class=0,
                    strategy="exit if p0 > 0.5 and index close < MA10",
                    usage="Full-history refit for in-sample explanations. Backtest uses annual out-of-sample fits.",
                )
                metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
                pd.Series(diagnostics, name="value").to_csv(directory / "final_fit_diagnostics.csv")
    manifest = {
        "setup_id": SETUP_ID,
        "stage": stage,
        "candidate": "selected8|0|hist_gb|04",
        "panel": "hybrid",
        "recipe": "legacy",
        "horizon_months": HORIZON,
        "parameters": parameters,
        "oversampling": False,
        "feature_policy": FEATURE_POLICY,
        "training_start": TRAIN_START,
        "first_prediction": SIGNAL_START,
        "last_signal": LAST_SIGNAL,
        "valuation": str(TERMINAL.date()),
        "risk_threshold": RISK_THRESHOLD,
        "trend_months": 10,
        "monthly_contribution": 100,
        "execution": "next trading close; return to full equity in February 2021",
        "inputs": {
            str(p.relative_to(MODELS_DIR.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [*sorted(DATA_DIR.glob("*.csv")), ARCHIVED_FEATURES, SPY_PATH]
        },
        "versions": {p: version(p) for p in ["scikit-learn", "numpy", "pandas", "shap"]},
        "figures": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(directory.glob("*.png"))
        },
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tracker.log_dict(manifest, "manifest.json")


def publish_figures(directory):
    """Publish the complete default run's images and compact audit tables to the gallery."""
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    required = (
        "comparison.csv",
        "scorecard.csv",
        "rollout_scorecard.csv",
        "fold_audit.csv",
        "episodes.csv",
    )
    if manifest["stage"] != "all" or not all((directory / file).exists() for file in required):
        raise ValueError("Publishing requires a complete setup 2567 pipeline run.")
    GALLERY.mkdir(parents=True, exist_ok=True)
    for file in [*manifest["figures"], *required, "manifest.json", "final_fit_diagnostics.csv"]:
        shutil.copy2(directory / file, GALLERY / file)
