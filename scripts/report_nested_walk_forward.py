"""Reconstruct annual decisions and compare frozen out-of-sample signals."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import ParameterGrid
from threadpoolctl import threadpool_limits

from models.src.config import DEFAULT_MODEL
from models.src.estimators import build_classifier, model_parameters
from models.src.nested_walk_forward import economic_thresholds, select_candidates, sufficient_history
from models.src.walk_forward import mature_index
from scripts.compare_ensembles import MODELS, best_threshold_by_f1, build_models
from scripts.compare_full_grid import FEATURE_SETS, GRIDS, HORIZONS, make_folds, metrics, predict_fold
from scripts.compare_signal_strategies import simulate
from scripts.run_nested_walk_forward import OUTPUT, ROOT, load_inputs, sha, stem

TERMINAL = pd.Timestamp("2026-01-02")
COMMON_END = "2020-12-31"
EXTERNAL_START = "1995-01-31"
SPY_RUN = ROOT.parent / "outputs/backtest-historico-2026-11-21"


def load_spy():
    path = SPY_RUN / "inputs/spy_adjusted.csv"
    if not path.exists():
        return None
    manifest = json.loads((SPY_RUN / "manifest.json").read_text())
    assert sha(path) == manifest["source_sha256"][path.name]
    close = pd.read_csv(path, parse_dates=["date"]).set_index("date").price.loc[:TERMINAL]
    assert close.index.is_unique and close.index.is_monotonic_increasing
    assert close.index[-1] == TERMINAL and close.index[0] < pd.Timestamp(EXTERNAL_START)
    assert np.isfinite(close).all() and close.gt(0).all()
    return close


def verify_report_inputs(out):
    manifest = json.loads((out / "manifest.json").read_text())
    for path, digest in manifest["inputs"].items():
        if Path(path).as_posix().startswith(("models/data/", "models/reference/")):
            assert sha(ROOT / path) == digest, f"Input data changed since training: {path}"
    historic = Path(manifest["historical_path"])
    assert json.loads((historic / "manifest.json").read_text()) == manifest["historical"]
    versions = json.loads((historic / "docs/experiments/multihorizon-grid/versions.json").read_text())
    assert all(versions[name] == value for name, value in manifest["versions"].items())
    return manifest


def load_candidates(out, historical, panel, h, recipe, target=None):
    risks, alerts, groups, identities = {}, {}, {}, []
    for policy in (("previous",) if panel == "archive" else FEATURE_SETS):
        for sampling in (False, True):
            for name in MODELS:
                key = stem(panel, h, policy, sampling, name)
                with np.load(out / "checkpoints" / f"{key}.npz") as f:
                    dates = pd.DatetimeIndex(f["dates"])
                    p0 = f["p0"]
                    if recipe == "legacy":
                        old_key = key.removeprefix("hybrid_")
                        old = pd.read_csv(historical / "checkpoints" / f"{old_key}_pred.csv.gz", parse_dates=["date"])
                        if target is not None:
                            np.testing.assert_array_equal(old.actual.to_numpy(), target.loc[old.date].to_numpy())
                        previous = old.pivot(index="date", columns="candidate", values="p0")
                        previous_alerts = old.pivot(index="date", columns="candidate", values="alert")
                        missing = pd.DatetimeIndex(f["legacy_dates"])
                        previous = pd.concat([previous, pd.DataFrame(f["legacy_p0"].T, index=missing)]).sort_index()
                        previous_alerts = pd.concat([previous_alerts, pd.DataFrame(f["legacy_alert"].T, index=missing)]).sort_index()
                        dates, p0 = previous.index, previous.to_numpy().T
                    ids = []
                    for i, params in enumerate(ParameterGrid(GRIDS[name])):
                        candidate = f"{policy}|{int(sampling)}|{name}|{i:02}"
                        risks[candidate] = pd.Series(p0[i], index=dates)
                        if recipe == "legacy":
                            alerts[candidate] = previous_alerts[i]
                        ids.append(candidate)
                        identities.append(dict(candidate=candidate, features=policy, oversampling=sampling,
                                               model=name, params=json.dumps(params, sort_keys=True)))
                    groups[policy, sampling, name] = ids
    risk = pd.DataFrame(risks)
    assert risk.index.is_unique and risk.index.equals(pd.date_range(risk.index[0], risk.index[-1], freq="ME"))
    assert np.isfinite(risk).all().all() and risk.ge(0).all().all() and risk.le(1).all().all()
    return risk, pd.DataFrame(alerts), groups, pd.DataFrame(identities)


def opportunities(close, dates, h, terminal):
    """Independent contributions bought at the first session after a month end."""
    index = close.index
    immediate = index[index.searchsorted(dates, side="right")]
    delayed = index[index.searchsorted(dates + pd.offsets.MonthEnd(h), side="right")]
    assert (immediate <= terminal).all()
    p = close.loc[terminal]
    return pd.DataFrame(dict(immediate_date=immediate, delayed_date=delayed,
                             immediate=100 * p / close.loc[immediate].to_numpy(),
                             delayed=np.where(delayed <= terminal, 100 * p / close.loc[delayed].to_numpy(), 100.0)), index=dates)


def economic_history(history, close, h, origin):
    terminal = close.index[close.index.searchsorted(origin, side="left") - 1]
    market = opportunities(close, history.index, h, terminal)
    market = market.loc[market.delayed_date < origin]
    return history.loc[market.index], market


def xirr(wealth, dates, terminal=TERMINAL):
    # Same convention as compare_signal_strategies.simulate, using positive external contributions.
    times = (terminal - dates).days.to_numpy() / 365.25
    def npv(log_rate):
        return wealth - np.sum(100 * np.exp(log_rate * times))
    return 100 * np.expm1(brentq(npv, -1.0, 1.0)) if npv(-1.0) * npv(1.0) < 0 else np.nan


def select_in_january(risk, target, groups, h, origin, close):
    dates = mature_index(risk.index, h, origin)
    history = risk.loc[dates]
    actual = target.loc[dates]
    winner, single, records = select_candidates(history, actual, groups)
    cut_history, market = economic_history(history, close, h, origin)
    return history, actual, winner, single, records, cut_history, market


def legacy_cut(members, year, values, target, h, risk, alerts, out, historical, cache):
    """Recreate the original fold-local F1(1) cutoff for the selected blend.

    Historical files already contain all candidate test probabilities and the
    development winners' validation series. Only other selected blend members
    need their validation probability refitted, with an OOS equality check.
    """
    if len(members) == 1 and not 2000 <= year <= 2004:
        policy, sampling, name, number = members[0].split("|")
        key = stem("hybrid", h, policy, bool(int(sampling)), name).removeprefix("hybrid_")
        predictions = pd.read_csv(historical / "checkpoints" / f"{key}_pred.csv.gz", parse_dates=["date"])
        thresholds = predictions.loc[predictions.candidate.eq(int(number)) & predictions.date.dt.year.eq(year), "threshold_p0"]
        assert len(thresholds) == 12 and thresholds.nunique() == 1
        return thresholds.iloc[0]
    series, actual = [], None
    for candidate in members:
        policy, sampling, name, number = candidate.split("|")
        key = stem("hybrid", h, policy, bool(int(sampling)), name)
        number = int(number)
        entry = candidate, year
        if entry not in cache:
            folds, _ = make_folds(values, target, h, policy, years=[year])
            fold = folds[0]
            if 2000 <= year <= 2004:
                with np.load(out / "checkpoints" / f"{key}.npz") as file:
                    lengths = file["legacy_val_lengths"]
                    i = year - 2000
                    start = sum(lengths[:i])
                    val = pd.Series(file["legacy_val"][number, start:start + lengths[i]], index=fold[5].index)
            else:
                old_key = key.removeprefix("hybrid_")
                rows = json.loads((historical / "checkpoints" / f"{old_key}.json").read_text())
                selected = next(row["candidate"] for row in rows if row["selected_by_dev"])
                if number == selected:
                    all_val = pd.read_csv(historical / "checkpoints" / f"{old_key}_val.csv.gz", parse_dates=["date"])
                    i = year - 1982 if year < 2000 else year - 2005 + 18
                    val = all_val.loc[all_val.fold.eq(i)].set_index("date").p0
                else:
                    template = build_models()[name]
                    template.set_params(**{k: 1 for k in template.get_params() if k.split("__")[-1] == "n_jobs"})
                    with threadpool_limits(limits=1):
                        pred, val = predict_fold(template, list(ParameterGrid(GRIDS[name]))[number], name, fold, bool(int(sampling)))
                    np.testing.assert_allclose(pred.p0, risk[candidate].loc[str(year)], rtol=1e-6, atol=1e-8)
            assert val.index.equals(fold[5].index)
            cache[entry] = val, fold[5]
        val, actual = cache[entry]
        series.append(val)
    p0 = pd.concat(series, axis=1).mean(axis=1)
    threshold, _ = best_threshold_by_f1(actual, 1 - p0, pos_label=1)
    return 1 - threshold


def annual_evaluate(risk, original_alerts, groups, target, close, h, start, end, recipe,
                    values, out, historical, scopes):
    outer, decisions, alternatives, fixed_risk, fixed_alert, fixed_cut = [], [], [], [], [], []
    cache = {}
    prior_history, prior_winner = None, None
    for year in range(start, end + 1):
        origin = pd.Timestamp(year, 1, 31)
        dates = risk.loc[str(year)].index
        assert len(dates) == 12
        history, actual, winner, single, records, econ, market = select_in_january(risk, target, groups, h, origin, close)
        n0 = int(actual.eq(0).sum())
        baseline = target.loc[mature_index(target.index, h, origin)].eq(0).mean()
        # On an uninterrupted annual calendar the shortened validation window
        # is exactly the prior January's mature history. Reuse its selection.
        diagnostic = (prior_winner if prior_history is not None and history.index[:-12].equals(prior_history)
                      else select_candidates(history.iloc[:-12], actual.iloc[:-12], groups)[0])
        prior_history, prior_winner = history.index, winner
        eligible = winner is not None
        # Rank fixed identities with the same annual economic rule, including the common fallback.
        cuts = np.full(risk.shape[1], np.inf)
        observed = risk.loc[dates].copy()
        if not eligible:
            observed.iloc[:, :] = baseline
        elif recipe == "full":
            cuts, _ = economic_thresholds(econ, market.immediate, market.delayed)
        fixed_risk.append(observed)
        fixed_alert.append((observed > cuts) if recipe == "full" else
                           (original_alerts.loc[dates] if eligible else pd.DataFrame(False, index=dates, columns=risk.columns)))
        fixed_cut.append(pd.DataFrame([cuts], index=[origin], columns=risk.columns))
        for ap, brier, members in records:
            alternatives.append(dict(origin=origin, members="+".join(members), AP0=ap, brier=brier,
                                     n=len(actual), n0=n0))
        for strategy in scopes:
            selected = winner if strategy == "annual_all" else single
            cut = np.inf
            if selected is None:
                members, ap, brier = (), np.nan, np.nan
                p0 = pd.Series(baseline, index=dates)
                active = pd.Series(False, index=dates)
            else:
                ap, brier, members = selected
                p0 = risk.loc[dates, list(members)].mean(axis=1)
                if recipe == "full":
                    blend = econ[list(members)].mean(axis=1).to_frame("risk")
                    cut = economic_thresholds(blend, market.immediate, market.delayed)[0][0]
                    active = p0 > cut
                elif len(members) == 1:
                    active = original_alerts.loc[dates, members[0]]
                    cut = legacy_cut(members, year, values, target, h, risk, original_alerts, out, historical, cache)
                    assert active.equals(p0.gt(cut)) or np.array_equal(active, p0.gt(cut))
                else:
                    cut = legacy_cut(members, year, values, target, h, risk, original_alerts, out, historical, cache)
                    active = p0 > cut
            member_text = "+".join(members) if members else "DCA_prevalence"
            decisions.append(dict(origin=origin, strategy=strategy, members=member_text, n_internal=len(actual),
                                  n0_internal=n0, last_mature=history.index[-1], economic_n=len(econ),
                                  last_economic=econ.index[-1] if len(econ) else None,
                                  internal_AP0=ap, internal_brier=brier, cutoff=cut, fallback=not eligible,
                                  diagnostic_members="+".join(diagnostic[2]) if diagnostic else "DCA_prevalence",
                                  diagnostic_changed=(diagnostic is None or diagnostic[2] != members) if strategy == "annual_all" and eligible else np.nan))
            outer.append(pd.DataFrame(dict(strategy=strategy, origin=origin, actual=target.loc[dates], p0=p0,
                                           alert=active, baseline_p0=baseline, members=member_text, cutoff=cut,
                                           fallback=not eligible), index=dates))
    return (pd.concat(outer), pd.DataFrame(decisions), pd.DataFrame(alternatives),
            pd.concat(fixed_risk), pd.concat(fixed_alert), pd.concat(fixed_cut))


def predictive(frame):
    result = metrics(frame)
    if frame.actual.nunique() != 2:
        result.update(AP0=np.nan, AP0_lift=np.nan, ROC_AUC=np.nan)
    result["baseline_brier"] = brier_score_loss(frame.actual.eq(0), frame.baseline_p0)
    result["brier_skill"] = 1 - result["brier"] / result["baseline_brier"] if result["baseline_brier"] else np.nan
    return result


def fast_portfolio(alerts, market):
    assert alerts.index.equals(market.index)
    wealth = market.immediate.sum() + alerts.astype(float).to_numpy() @ (market.delayed - market.immediate).to_numpy()
    dates = pd.DatetimeIndex(market.immediate_date)
    dca = xirr(market.immediate.sum(), dates)
    return dict(wealth=wealth, roi_pct=100 * (wealth / (100 * len(market)) - 1),
                xirr_pct=xirr(wealth, dates), dca_xirr_pct=dca, delta_xirr_pp=xirr(wealth, dates) - dca)


def summarize(frame, close, h, scenario="base", wait=None, fee=0, rate=0):
    wait = wait or h
    model, ledger = simulate(frame, close, f"delay_{wait}", TERMINAL, fee_bps=fee, cash_rate=rate)
    dates = close.index[close.index.searchsorted(frame.index, side="right")]
    dca_wealth = (100 * close.loc[TERMINAL] / close.loc[dates]).sum() / (1 + fee / 10000)
    dca_roi = 100 * (dca_wealth / (100 * len(frame)) - 1)
    dca_xirr = xirr(dca_wealth, dates)
    if not frame.alert.any():
        assert abs(model["wealth"] - dca_wealth) < 1e-7
        np.testing.assert_allclose(model["xirr_pct"], dca_xirr, atol=1e-9)
        dca_roi, dca_xirr = model["roi_pct"], model["xirr_pct"]
    adverse = frame.index[frame.actual.eq(0)]
    independent, previous_end = 0, pd.Timestamp.min
    for date in adverse:
        if date > previous_end:
            independent += 1
            previous_end = date + pd.offsets.MonthEnd(h)
    return {**predictive(frame), **model, "scenario": scenario, "dca_roi_pct": dca_roi,
            "dca_xirr_pct": dca_xirr, "delta_xirr_pp": model["xirr_pct"] - dca_xirr,
            "delta_roi_pp": model["roi_pct"] - dca_roi, "nonoverlapping_adverse": independent,
            "sessions_with_cash": int(ledger.cash.gt(1e-7).sum())}, ledger


def sensitivity(frame, close, h):
    scenarios = [("base", frame, h, 0, 0), ("fixed36", frame, 36, 0, 0),
                 ("fee10", frame, h, 10, 0), ("fee25", frame, h, 25, 0),
                 ("cash2", frame, h, 0, 0.02)]
    for lo, hi in [(1998, 2002), (2005, 2008)]:
        filtered = frame.loc[~frame.index.year.isin(range(lo, hi + 1))]
        if len(filtered):
            scenarios.append((f"exclude_{lo}_{hi}", filtered, h, 0, 0))
    return [summarize(f, close, h, label, wait, fee, rate)[0] for label, f, wait, fee, rate in scenarios]


def rank_fixed(risk, raw, alerts, baseline, target, identities, close, h):
    market = opportunities(close, risk.index, h, TERMINAL)
    common = opportunities(close, risk.index, 36, TERMINAL)
    periods = [~risk.index.year.isin(range(lo, hi + 1)) for lo, hi in [(1998, 2002), (2005, 2008)]]
    rows = []
    for candidate in risk.columns:
        frame = pd.DataFrame(dict(actual=target.loc[risk.index], p0=risk[candidate], alert=alerts[candidate], baseline_p0=baseline))
        raw_ap = average_precision_score(frame.actual.eq(0), raw.loc[risk.index, candidate])
        row = dict(candidate=candidate, raw_AP0=raw_ap, **predictive(frame), **fast_portfolio(frame.alert, market))
        row["fixed36_delta_xirr_pp"] = fast_portfolio(frame.alert, common)["delta_xirr_pp"]
        for label, mask in zip(("exclude_1998_2002", "exclude_2005_2008"), periods):
            row[f"{label}_delta_xirr_pp"] = fast_portfolio(frame.alert.loc[mask], market.loc[mask])["delta_xirr_pp"]
        rows.append(row)
    table = pd.DataFrame(rows).merge(identities, on="candidate").sort_values(["AP0", "brier", "candidate"], ascending=[False, True, True])
    table.insert(0, "rank_AP0", np.arange(1, len(table) + 1))
    table["rank_raw_AP0"] = table.raw_AP0.rank(ascending=False, method="min").astype(int)
    table["rank_XIRR"] = table.delta_xirr_pp.rank(ascending=False, method="min").astype(int)
    return table


def tag(frame, **labels):
    return frame.assign(**labels)


def markdown_table(frame, columns):
    def format_value(x):
        if pd.isna(x):
            return "—"
        if isinstance(x, (float, np.floating)):
            return f"{x:.4f}"
        return str(x).replace("|", "\\|")
    return "\n".join(["| " + " | ".join(columns) + " |",
                       "| " + " | ".join(["---"] * len(columns)) + " |",
                       *["| " + " | ".join(format_value(x) for x in row) + " |"
                         for row in frame[columns].itertuples(index=False, name=None)]])


def write_report(tables, out, suffix):
    ranking, comparison = tables["ranking"], tables["comparison"]
    decisions, sensitivity_table = tables["annual_decisions"], tables["sensitivity"]
    keys = ["panel", "horizon", "internal_start", "recipe", "strategy", "period"]
    common = comparison.loc[comparison.period.eq("1995-2020")].copy()
    robust = sensitivity_table.loc[sensitivity_table.period.eq("1995-2020")]
    if len(robust):
        robust = robust.pivot(index=keys, columns="scenario", values="delta_xirr_pp").reset_index()
        common = common.merge(robust[keys + ["fee10", "exclude_1998_2002", "exclude_2005_2008"]], on=keys, how="left")
        common["robust_positive"] = common[["delta_xirr_pp", "fee10", "exclude_1998_2002", "exclude_2005_2008"]].gt(1e-9).all(axis=1)
    annual_decisions = decisions.loc[decisions.strategy.eq("annual_all") & (pd.to_datetime(decisions.origin).dt.year <= 2020)]
    activation_keys = ["panel", "horizon", "internal_start", "recipe"]
    activation = annual_decisions.loc[~annual_decisions.fallback].groupby(activation_keys).agg(
        first_active=("origin", "min"), annual_choices=("members", "nunique"), diagnostic_changes=("diagnostic_changed", "sum")).reset_index()
    coverage = annual_decisions.groupby(activation_keys).fallback.agg(["size", "sum"]).reset_index().rename(columns={"size": "years", "sum": "fallback_years"})
    activation = coverage.merge(activation, on=activation_keys, how="left")
    ranking_groups = ["panel", "horizon", "internal_start", "recipe"]
    top = ranking.loc[ranking.rank_AP0.le(3)].sort_values([*ranking_groups, "rank_AP0"])
    raw_leaders = ranking.sort_values(["raw_AP0", "brier", "candidate"], ascending=[False, True, True]).groupby(ranking_groups, sort=False).head(1)
    economic_leaders = ranking.sort_values(["delta_xirr_pp", "AP0", "candidate"], ascending=[False, False, True]).groupby(ranking_groups, sort=False).head(1)
    fixed_robust = ranking.loc[ranking.robust_positive].sort_values(["delta_xirr_pp", "AP0", "candidate"], ascending=[False, False, True])
    robust_counts = ranking.groupby(ranking_groups).robust_positive.agg(["size", "sum"]).reset_index().rename(columns={"size": "candidates", "sum": "robust_candidates"})
    dynamic = common.loc[common.strategy.isin(["annual_all", "annual_single"])].sort_values(["delta_xirr_pp", "AP0_lift"], ascending=False).copy()
    dynamic["rank_XIRR"] = np.arange(1, len(dynamic) + 1)
    dynamic["rank_AP0_lift"] = dynamic.AP0_lift.rank(ascending=False, method="min").astype(int)
    dynamic.to_csv(out / f"dynamic_ranking{suffix}.csv", index=False)
    top_cols = [*ranking_groups, "rank_AP0", "candidate", "AP0", "raw_AP0", "AP0_lift", "brier", "delta_xirr_pp", "rank_XIRR"]
    comparison_cols = [*ranking_groups, "strategy", "AP0", "AP0_lift", "brier_skill", "alerts", "xirr_pct", "delta_xirr_pp", "max_drawdown_pct"]
    blocks = tables["blocks"].loc[tables["blocks"].strategy.isin(["annual_all", "annual_single"])].copy()
    blocks["positive_economic"] = blocks.delta_xirr_pp.gt(0)
    blocks["positive_predictive"] = blocks.AP0_lift.gt(1).where(blocks.AP0.notna(), np.nan)
    block_summary = blocks.groupby([*ranking_groups, "strategy"]).agg(
        blocks=("period", "size"), better_XIRR=("positive_economic", "sum"),
        evaluable_AP0=("AP0", "count"), better_AP0=("positive_predictive", "sum"),
        worst_delta_XIRR=("delta_xirr_pp", "min"), best_delta_XIRR=("delta_xirr_pp", "max")).reset_index()
    text = ["# Evaluación nested walk-forward", "",
            "Calendario principal enero de 1995 a diciembre de 2020. Valoración al cierre del 2 de enero de 2026. Aportaciones de 100 por mes, índice de precios, sin dividendos, costes ni impuestos en el escenario base.", "",
            "La política anual selecciona las configuraciones y combinaciones equiponderadas por AP₀ maduro, con desempate por Brier e identificador. Se congelan el ajuste y el corte durante doce meses. Ante muestra insuficiente se emite la prevalencia madura y se aplica DCA. El selector restringido a candidatos individuales usa las mismas reglas.", "",
            "El panel `archive` usa cuatro series archivadas con ausencias conservadas. `hybrid` mantiene los niveles de HOUST/TOTALSA y el ERP corregido, con series macro revisadas. Las predicciones tras ROS son puntuaciones de ordenación sin calibrar.", "",
            "## Comparación común y controles", "", markdown_table(common, comparison_cols), "",
            "AP₀/prev es el lift respecto de la prevalencia del periodo. `brier_skill` mide la mejora respecto a la prevalencia disponible en cada origen. La XIRR y su diferencia frente a DCA están en puntos porcentuales. `fixed_best` son líderes descriptivos del calendario, con selección de alerta previa a cada año, y su identidad elegida retrospectivamente.", "",
            "## Ranking individual por horizonte", "", markdown_table(top, top_cols), "",
            "El CSV completo contiene todos los candidatos y sus parámetros, ranks alternativos y sensibilidad por episodio. AP₀ incorpora el respaldo común, mientras que `raw_AP0` usa la puntuación OOS del candidato durante todo el calendario. Los resultados externos solo se usan para describir el ranking.", "",
            "### Líderes individuales por AP₀ de la señal original", "", markdown_table(raw_leaders, [*ranking_groups, "candidate", "params", "raw_AP0", "AP0", "delta_xirr_pp"]), "",
            "### Líderes individuales por diferencia de XIRR", "", markdown_table(economic_leaders, [*ranking_groups, "candidate", "params", "AP0", "delta_xirr_pp"]), "",
            "### Robustez descriptiva de identidades fijas", "", markdown_table(robust_counts, list(robust_counts.columns)), "",
            "Mejores identidades por XIRR entre las que cumplen el criterio de mejora base, coste y exclusiones.", "",
            markdown_table(fixed_robust.groupby(ranking_groups, sort=False).head(1), [*ranking_groups, "candidate", "params", "raw_AP0", "delta_xirr_pp", "fee10_delta_xirr_pp", "exclude_1998_2002_delta_xirr_pp", "exclude_2005_2008_delta_xirr_pp"]), "",
            "Estas identidades se ordenan descriptivamente sobre el calendario externo compartido. El periodo no proporciona una validación independiente de la identidad que encabeza el ranking.", "",
            "## Ranking de procedimientos anuales", "", markdown_table(dynamic, ["rank_XIRR", "rank_AP0_lift", *comparison_cols, "robust_positive"]), "",
            "El ranking compara procedimientos definidos antes de la ejecución. El orden obtenido describe este histórico y no modifica las decisiones de enero.", "",
            "## Activación y estabilidad de la selección", "", markdown_table(activation, list(activation.columns)), "",
            "El diagnóstico omite los últimos doce meses maduros y conserva la selección inicial. El fichero de bloques muestra AP₀, XIRR, caída máxima y el número de intervalos adversos no solapados por separado.", "",
            markdown_table(block_summary, list(block_summary.columns)), "",
            "Cada bloque empieza con una cartera vacía, usa las aportaciones de esos años y se valora en la misma fecha terminal. Los bloques de una sola clase quedan excluidos del recuento AP₀ evaluable.", "",
            "## Robustez de la ventaja económica", ""]
    if "robust_positive" in common:
        text.extend([markdown_table(common, [*ranking_groups, "strategy", "delta_xirr_pp", "fee10", "exclude_1998_2002", "exclude_2005_2008", "robust_positive"]), ""])
        promising = dynamic.loc[dynamic.robust_positive]
        text.append(("Cumplen simultáneamente el criterio de mejora base, coste y exclusiones " +
                     ", ".join(f"{r.panel}, {r.horizon}m, inicio {r.internal_start}, {r.recipe}, {r.strategy}" for r in promising.itertuples()) + ".")
                    if len(promising) else "Ningún procedimiento anual cumple simultáneamente el criterio de mejora base, coste y exclusiones en este calendario.")
        text.append("")
    spy = sensitivity_table.loc[sensitivity_table.period.eq("1995-2020") & sensitivity_table.scenario.eq("spy_adjusted") & sensitivity_table.strategy.isin(["annual_all", "annual_single"])]
    if len(spy):
        text.extend(["### Sensibilidad con SPY ajustado", "", markdown_table(spy, [*ranking_groups, "strategy", "xirr_pct", "dca_xirr_pct", "delta_xirr_pp"]), ""])
    history = comparison.loc[comparison.period.eq("2005-2020") & comparison.strategy.isin(["annual_all", "historical_fixed_2005", "official_lightgbm", "DCA_prevalence"])]
    text.extend(["## Control del estudio histórico, 2005–2020", "", markdown_table(history, comparison_cols), "",
                 "La receta `legacy` conserva el ajuste y corte F1 de clase 1 de la búsqueda corregida. Los años 2000–2004 se generaron con el mismo código y las probabilidades históricas se reutilizaron tras verificar huellas y ventanas. La receta `full` reajusta sobre toda la muestra madura y elige el corte económico anual.", "",
                 "## Interpretación", "", "Las etiquetas de varios meses se solapan y el número de crisis independientes es reducido. Las series revisadas y la investigación previa sobre este periodo limitan la generalización. La validación prospectiva requiere señales futuras con la receta congelada. La prueba de efectivo al 2% conserva el interés en efectivo según la simulación existente.", "",
                 "La sensibilidad `spy_adjusted` reutiliza las señales congeladas con los cierres ajustados del ETF SPY del backtest histórico local, cuya huella SHA-256 se ha verificado. El precio ajustado aproxima la reinversión de dividendos del ETF. Las etiquetas y la selección se mantienen en el S&P 500 de precios." if sensitivity_table.scenario.eq("spy_adjusted").any() else "La sensibilidad de dividendos queda pendiente por ausencia del histórico ajustado local.", "",
                 "## Archivos", "", "- `ranking.csv`: configuraciones individuales, métricas y sensibilidad.",
                 "- `comparison.csv`, `blocks.csv`, `sensitivity.csv`: métricas de los procedimientos.",
                 "- `annual_decisions.csv`, `annual_alternatives.csv.gz`: decisiones y puntuaciones internas.",
                 "- `outer_signals.csv.gz`, `fixed_predictions_*.csv.gz`, `fixed_cutoffs_*.csv`: señales y cortes congelados.",
                 "- `fit_audit.csv`, `checkpoints/`, `manifest.json`: procedencia y reconstrucción del entrenamiento."])
    (out / f"report{suffix}.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    # This is a static, reproducible export of computed results, with native Excel filters.
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    with pd.ExcelWriter(out / f"results{suffix}.xlsx", engine="openpyxl") as writer:
        for sheet, table in [("Comparacion", comparison), ("Ranking", ranking), ("Ranking anual", dynamic), ("Seleccion anual", decisions),
                             ("Bloques", tables["blocks"]), ("Estabilidad", block_summary), ("Sensibilidad", sensitivity_table),
                             ("Activacion", activation)]:
            table.to_excel(writer, sheet_name=sheet, index=False)
            ws = writer.sheets[sheet]
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for cell in ws[1]:
                cell.fill = PatternFill("solid", fgColor="243F60")
                cell.font = Font(color="FFFFFF", bold=True)
                cell.alignment = Alignment(wrap_text=True, vertical="center")
            ws.row_dimensions[1].height = 30
            for i, col in enumerate(table.columns, 1):
                width = max(len(col) + 2, min(55, table[col].astype(str).str.len().max() + 2))
                ws.column_dimensions[get_column_letter(i)].width = min(width, 55)
                if pd.api.types.is_float_dtype(table[col]):
                    for cell in ws[get_column_letter(i)][1:]:
                        if isinstance(cell.value, (float, int)):
                            cell.number_format = "0.0000"


def describe_fixed_finalists(tables, out, close, inputs):
    """Detailed economic accounting for descriptive leaders, leaving annual policies frozen."""
    ranking = tables["ranking"]
    historical = Path(verify_report_inputs(out)["historical_path"])
    hybrid = ranking.loc[ranking.panel.eq("hybrid")]
    robust = hybrid.loc[hybrid.robust_positive]
    finalists = [
        ("fixed_raw_lift_leader_descriptive", hybrid.sort_values(["raw_AP0_lift", "brier"], ascending=[False, True]).iloc[0]),
        ("fixed_XIRR_leader_descriptive", hybrid.sort_values(["delta_xirr_pp", "AP0"], ascending=False).iloc[0]),
        ("fixed_full_raw_lift_leader_descriptive", hybrid.loc[hybrid.recipe.eq("full")].sort_values(["raw_AP0_lift", "brier"], ascending=[False, True]).iloc[0]),
    ]
    if len(robust):
        finalists.append(("fixed_robust_XIRR_leader_descriptive", robust.sort_values(["delta_xirr_pp", "AP0"], ascending=False).iloc[0]))
    signal_rows, summaries, sensitivity_rows, blocks = [], [], [], []
    signals = tables["outer_signals"]
    for strategy, row in finalists:
        label = dict(panel=row.panel, horizon=row.horizon, internal_start=row.internal_start, recipe=row.recipe, strategy=strategy)
        values, target = inputs[row.panel, row.horizon]
        annual = signals.loc[signals.panel.eq(row.panel) & signals.horizon.eq(row.horizon) & signals.recipe.eq(row.recipe) &
                             signals.internal_start.eq(row.internal_start) & signals.strategy.eq("annual_all")].copy()
        annual = annual.assign(date=pd.to_datetime(annual.date)).set_index("date").sort_index().loc[:COMMON_END]
        fallback = annual.fallback.astype(bool)
        if row.recipe == "legacy":
            risks, alerts, _, _ = load_candidates(out, historical, row.panel, row.horizon, row.recipe, target)
            p0 = risks.loc[annual.index, row.candidate].where(~fallback, annual.baseline_p0)
            active = alerts.loc[annual.index, row.candidate].where(~fallback, False)
            cuts = {year: (np.inf if fallback.loc[str(year)].all() else legacy_cut((row.candidate,), year, values, target, row.horizon, risks, alerts, out, historical, {}))
                    for year in annual.index.year.unique()}
            cutoff = pd.Series(annual.index.year.map(cuts), index=annual.index)
        else:
            fixed = pd.read_csv(out / f"fixed_predictions_{row.panel}_{row.horizon}_{row.internal_start}.csv.gz", parse_dates=["date"])
            fixed = fixed.loc[fixed.candidate.eq(row.candidate)].set_index("date").loc[annual.index]
            p0, active = fixed.p0, fixed.alert
            cuts = pd.read_csv(out / f"fixed_cutoffs_{row.panel}_{row.horizon}_{row.internal_start}.csv", parse_dates=["origin"]).set_index("origin")[row.candidate]
            cutoff = pd.Series(annual.index.year.map(dict(zip(cuts.index.year, cuts))), index=annual.index)
        frame = pd.DataFrame(dict(actual=target.loc[annual.index], p0=p0, alert=active, baseline_p0=annual.baseline_p0,
                                  cutoff=cutoff, members=row.candidate, fallback=fallback,
                                  origin=pd.to_datetime(annual.origin)), index=annual.index)
        assert np.array_equal(frame.alert, frame.p0.gt(frame.cutoff))
        signal_rows.append(tag(frame.rename_axis("date").reset_index(), **label))
        for period, sub in [("1995-2020", frame), ("2005-2020", frame.loc["2005":])]:
            result, ledger = summarize(sub, close, row.horizon)
            summaries.append(dict(**label, period=period, **result))
            sensitivity_rows.extend(dict(**label, period=period, **item) for item in sensitivity(sub, close, row.horizon))
            if period == "1995-2020":
                np.testing.assert_allclose(result["delta_xirr_pp"], row.delta_xirr_pp, atol=1e-8)
                ledger.to_csv(out / f"portfolio_{row.panel}_{row.horizon}_{row.internal_start}_{row.recipe}_{strategy}.csv.gz")
        for lo in range(1995, 2021, 5):
            sub = frame.loc[str(lo):str(min(lo + 4, 2020))]
            result, _ = summarize(sub, close, row.horizon)
            blocks.append(dict(**label, period=f"{lo}-{min(lo + 4, 2020)}", **result))
    tables["outer_signals"] = pd.concat([signals, *signal_rows], ignore_index=True)
    for key, rows in [("comparison", summaries), ("sensitivity", sensitivity_rows), ("blocks", blocks)]:
        tables[key] = pd.concat([tables[key], pd.DataFrame(rows)], ignore_index=True)


def finalize(tables, out, suffix):
    decisions, alternatives, signals = (tables[name] for name in ("annual_decisions", "annual_alternatives", "outer_signals"))
    group = ["panel", "horizon", "internal_start", "recipe", "origin"]
    alternatives = alternatives.sort_values(["AP0", "brier", "members"], ascending=[False, True, True])
    best_all = alternatives.groupby(group).head(1).set_index(group)
    best_single = alternatives.loc[~alternatives.members.str.contains("+", regex=False)].groupby(group).head(1).set_index(group)
    for strategy, candidates in (("annual_all", best_all), ("annual_single", best_single)):
        chosen = decisions.loc[~decisions.fallback & decisions.strategy.eq(strategy)].set_index(group)
        assert chosen.members.equals(candidates.loc[chosen.index].members)
        np.testing.assert_allclose(chosen.internal_AP0, candidates.loc[chosen.index].AP0)
        np.testing.assert_allclose(chosen.internal_brier, candidates.loc[chosen.index].brier)
    for h, sub in decisions.groupby("horizon"):
        assert (pd.to_datetime(sub.last_mature) + pd.offsets.MonthEnd(int(h)) < pd.to_datetime(sub.origin)).all()
    annual = signals.loc[signals.strategy.isin(["annual_all", "annual_single"])].copy()
    annual["origin"] = pd.to_datetime(annual.origin)
    assert annual.groupby([*group, "strategy"]).size().eq(12).all()
    assert not annual.duplicated([*group, "strategy", "date"]).any()
    assert np.array_equal(annual.alert.astype(bool), annual.p0.gt(annual.cutoff))
    assert not annual.loc[annual.fallback.astype(bool), "alert"].any()
    # Attach a purchase ledger for every strategy on exactly its own signal calendar.
    close, inputs = load_inputs()
    # All fixed-candidate contributions execute by valuation. With a constant
    # purchase fee their terminal wealth scales by the same 1/(1+fee) factor
    # as DCA, so the cost sensitivity requires no repeated model or daily fit.
    ranking = tables["ranking"]
    dates = pd.date_range(EXTERNAL_START, COMMON_END, freq="ME")
    market = opportunities(close, dates, 36, TERMINAL)
    contribution_dates = pd.DatetimeIndex(market.immediate_date)
    fee_dca = xirr(market.immediate.sum() / 1.001, contribution_dates)
    ranking["fee10_delta_xirr_pp"] = ranking.wealth.map(lambda wealth: xirr(wealth / 1.001, contribution_dates) - fee_dca)
    ranking["raw_AP0_lift"] = ranking.raw_AP0 / ranking.prevalence0
    ranking["robust_positive"] = ranking[["delta_xirr_pp", "fee10_delta_xirr_pp", "exclude_1998_2002_delta_xirr_pp", "exclude_2005_2008_delta_xirr_pp"]].gt(1e-9).all(axis=1)
    if not suffix:
        describe_fixed_finalists(tables, out, close, inputs)
        signals = tables["outer_signals"]
        # Independently reconstruct every annual probability and chosen internal
        # score from the candidate cache, including the fallback years.
        manifest = verify_report_inputs(out)
        historical = Path(manifest["historical_path"])
        for (panel, h, recipe), sub in annual.groupby(["panel", "horizon", "recipe"]):
            _, target = inputs[panel, h]
            risks, _, _, _ = load_candidates(out, historical, panel, h, recipe, target)
            for (internal_start, strategy, origin), year in sub.groupby(["internal_start", "strategy", "origin"]):
                dates = pd.DatetimeIndex(pd.to_datetime(year.date))
                assert dates.equals(pd.date_range(origin, periods=12, freq="ME"))
                np.testing.assert_array_equal(year.actual, target.loc[dates])
                p0 = target.loc[mature_index(target.index, h, origin)].eq(0).mean()
                np.testing.assert_allclose(year.baseline_p0, p0)
                record = decisions.loc[decisions.panel.eq(panel) & decisions.horizon.eq(h) &
                                       decisions.recipe.eq(recipe) & decisions.internal_start.eq(internal_start) &
                                       decisions.strategy.eq(strategy) & pd.to_datetime(decisions.origin).eq(origin)].iloc[0]
                start = risks.loc[str(internal_start):]
                history = start.loc[mature_index(start.index, h, origin)]
                actual = target.loc[history.index]
                assert len(actual) == record.n_internal and actual.eq(0).sum() == record.n0_internal
                assert sufficient_history(actual) == (not record.fallback)
                if record.fallback:
                    np.testing.assert_allclose(year.p0, p0)
                    assert not year.alert.any()
                    continue
                members = record.members.split("+")
                np.testing.assert_allclose(year.p0, start.loc[dates, members].mean(axis=1), atol=1e-12)
                internal_p0 = history[members].mean(axis=1)
                assert np.isclose(record.internal_AP0, average_precision_score(actual.eq(0), internal_p0))
                assert np.isclose(record.internal_brier, brier_score_loss(actual.eq(0), internal_p0))
                if recipe == "full":
                    eligible, market = economic_history(internal_p0.to_frame("risk"), close, h, origin)
                    threshold, _ = economic_thresholds(eligible, market.immediate, market.delayed)
                    np.testing.assert_allclose(record.cutoff, threshold[0], atol=1e-12)
    dates = pd.DatetimeIndex(pd.to_datetime(signals.date))
    signals["label_end"] = [d + pd.offsets.MonthEnd(int(h)) for d, h in zip(dates, signals.horizon)]
    signals["contribution_date"] = close.index[close.index.searchsorted(dates, side="right")]
    due = pd.DatetimeIndex(pd.Series(dates).where(~signals.alert.astype(bool).reset_index(drop=True), signals.label_end.reset_index(drop=True)))
    signals["buy_date"] = close.index[close.index.searchsorted(due, side="right")]
    assert (signals.buy_date <= TERMINAL).all() and (signals.buy_date >= signals.contribution_date).all()
    spy = load_spy()
    if spy is not None:
        # Account for the ETF's adjusted prices without retraining or changing signals.
        assert pd.DatetimeIndex(signals.buy_date).isin(spy.index).all()
        assert pd.DatetimeIndex(signals.contribution_date).isin(spy.index).all()
        assert close.loc["1995":TERMINAL].index.equals(spy.loc["1995":TERMINAL].index)
        keys = ["panel", "horizon", "internal_start", "recipe", "strategy"]
        sensitivity_table = tables["sensitivity"]
        done = set(sensitivity_table.loc[sensitivity_table.scenario.eq("spy_adjusted"), keys + ["period"]].itertuples(index=False, name=None))
        additional = []
        for key, frame in signals.groupby(keys):
            frame = frame.assign(date=pd.to_datetime(frame.date)).set_index("date").sort_index()
            for period, start in [("1995-2020", "1995"), ("2005-2020", "2005")]:
                if key + (period,) in done or (key[-1] == "historical_fixed_2005" and start == "1995"):
                    continue
                subframe = frame.loc[start:"2020"]
                if len(subframe):
                    result, _ = summarize(subframe, spy, int(key[1]), scenario="spy_adjusted")
                    additional.append(dict(zip(keys, key), period=period, **result))
        if additional:
            tables["sensitivity"] = pd.concat([sensitivity_table, pd.DataFrame(additional)], ignore_index=True)
    for name, table in tables.items():
        extension = ".csv.gz" if name in ("annual_alternatives", "outer_signals") else ".csv"
        table.to_csv(out / f"{name}{suffix}{extension}", index=False)
    write_report(tables, out, suffix)
    report_manifest = {"report_code_sha256": sha(Path(__file__)), "training_manifest_sha256": sha(out / "manifest.json"),
                       "annual_decisions_verified": len(decisions), "outer_rows_verified": len(annual),
                       "candidate_ranking_rows": len(tables["ranking"])}
    if spy is not None:
        report_manifest["spy_adjusted_sha256"] = sha(SPY_RUN / "inputs/spy_adjusted.csv")
    (out / f"report_manifest{suffix}.json").write_text(json.dumps(report_manifest, indent=2), encoding="utf-8")


def merge_reports(out):
    names = ["ranking", "annual_decisions", "annual_alternatives", "outer_signals", "comparison", "blocks", "sensitivity"]
    parts = ["_archive_36", *[f"_hybrid_{h}" for h in HORIZONS]]
    tables = {}
    for name in names:
        extension = ".csv.gz" if name in ("annual_alternatives", "outer_signals") else ".csv"
        tables[name] = pd.concat([pd.read_csv(out / f"{name}{part}{extension}", float_precision="round_trip") for part in parts], ignore_index=True)
    # Older horizon reports may already contain the dynamic legacy comparison but
    # have omitted the descriptive ranking of fixed legacy identities. Rebuild
    # it directly from the saved probabilities and annual fallback ledger.
    manifest = verify_report_inputs(out)
    for part in parts:
        audit = json.loads((out / f"report_manifest{part}.json").read_text())
        assert audit["training_manifest_sha256"] == sha(out / "manifest.json")
    missing = [h for h in HORIZONS if not (tables["ranking"].horizon.eq(h) & tables["ranking"].recipe.eq("legacy")).any()]
    if missing:
        close, inputs = load_inputs()
        for h in missing:
            _, target = inputs["hybrid", h]
            risk, alerts, _, identities = load_candidates(out, Path(manifest["historical_path"]), "hybrid", h, "legacy", target)
            signals = tables["outer_signals"]
            annual = signals.loc[signals.horizon.eq(h) & signals.recipe.eq("legacy") & signals.strategy.eq("annual_all")].copy()
            annual = annual.assign(date=pd.to_datetime(annual.date)).set_index("date").sort_index()
            observed = risk.loc[annual.index].copy()
            active = alerts.loc[annual.index].copy()
            fallback = annual.fallback.astype(bool)
            observed.loc[fallback, :] = np.broadcast_to(annual.loc[fallback, "baseline_p0"].to_numpy()[:, None], (fallback.sum(), observed.shape[1]))
            active.loc[fallback, :] = False
            extra = rank_fixed(observed, risk, active, annual.baseline_p0, target, identities, close, h)
            tables["ranking"] = pd.concat([tables["ranking"], tag(extra, panel="hybrid", horizon=h, internal_start=1982, recipe="legacy")], ignore_index=True)
    assert len(tables["ranking"]) == 1476 * 2 + 82 * 2
    assert not tables["ranking"].duplicated(["panel", "horizon", "internal_start", "recipe", "candidate"]).any()
    assert json.loads((out / "training_complete.json").read_text())["groups"] == 228
    audit = []
    checkpoints = {}
    for path in sorted((out / "checkpoints").glob("*.npz")):
        checkpoints[path.name] = sha(path)
        panel, horizon, policy, sampling, name = path.stem.split("_", 4)
        with np.load(path) as file:
            years = pd.DatetimeIndex(file["dates"]).year.unique()
            params = list(ParameterGrid(GRIDS[name]))
            assert file["p0"].shape == (len(params), len(years) * 12)
            for i, setting in enumerate(params):
                audit.extend(dict(panel=panel, horizon=int(horizon[1:]), features=policy, oversampling=bool(int(sampling)),
                                  model=name, candidate=i, params=json.dumps(setting, sort_keys=True), year=year,
                                  trees=int(trees), fit_status=reason)
                             for year, trees, reason in zip(years, file["trees"][i], file["reasons"][i]))
    assert len(checkpoints) == 228
    assert len(audit) == 62238
    pd.DataFrame(audit).to_csv(out / "candidate_fit_audit.csv.gz", index=False)
    (out / "checkpoint_sha256.json").write_text(json.dumps(checkpoints, indent=2), encoding="utf-8")
    old_dir = Path(manifest["historical_path"])
    previous = sorted((old_dir / "checkpoints").glob("*.json")) + sorted((old_dir / "checkpoints").glob("*.csv.gz"))
    assert len(previous) == 216 * 3
    previous.extend(old_dir / name for name in ("manifest.json", "feature_audit.csv", "development_winners.csv", "selected_predictions.csv.gz"))
    (out / "historical_reuse_sha256.json").write_text(json.dumps({p.relative_to(old_dir).as_posix(): sha(p) for p in previous}, indent=2), encoding="utf-8")
    folds = pd.read_csv(out / "fit_audit.csv", parse_dates=["origin", "train_end", "early_fit_end", "early_validation_start", "early_validation_end"])
    for h, sub in folds.groupby("horizon"):
        gap = pd.offsets.MonthEnd(int(h))
        assert (sub.train_end + gap < sub.origin).all()
        assert (sub.early_fit_end + gap < sub.early_validation_start).all()
        assert (sub.early_validation_end + gap < sub.origin).all()
    finalize(tables, out, "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=OUTPUT)
    parser.add_argument("--only", type=int, nargs="+", default=list(HORIZONS))
    parser.add_argument("--panel", choices=["both", "archive", "hybrid"], default="both")
    parser.add_argument("--merge-completed", action="store_true", help="Merge independently verified horizon reports")
    args = parser.parse_args()
    out = args.input.resolve()
    if args.merge_completed:
        merge_reports(out)
        return
    manifest = verify_report_inputs(out)
    historical = Path(manifest["historical_path"])
    close, inputs = load_inputs()
    all_ranking, all_decisions, all_alternatives, all_signals, all_summary, all_blocks, all_sensitivity = [], [], [], [], [], [], []
    combinations = [("archive", 36, 1982), ("archive", 36, 1972)] + [("hybrid", h, 1982) for h in HORIZONS]
    for panel, h, internal_start in combinations:
        if h not in args.only or args.panel not in ("both", panel):
            continue
        values, target = inputs[panel, h]
        for recipe in (("full", "legacy") if panel == "hybrid" else ("full",)):
            label = dict(panel=panel, horizon=h, internal_start=internal_start, recipe=recipe)
            print(f"Reporting {label}", flush=True)
            risk, alerts, groups, identities = load_candidates(out, historical, panel, h, recipe, target)
            risk = risk.loc[str(internal_start):]
            end = risk.index[-1].year
            outer, decisions, alternatives, fixed, fixed_alerts, cuts = annual_evaluate(
                risk, alerts, groups, target, close, h, 1995, end, recipe, values, out, historical,
                ("annual_all", "annual_single"))
            all_decisions.append(tag(decisions, **label))
            all_alternatives.append(tag(alternatives, **label))
            baseline = outer.loc[outer.strategy.eq("annual_all"), "baseline_p0"]
            ranking = rank_fixed(fixed.loc[:COMMON_END], risk, fixed_alerts.loc[:COMMON_END], baseline.loc[:COMMON_END], target, identities, close, h)
            all_ranking.append(tag(ranking, **label))
            if recipe == "full":
                # The descriptive best-by-AP and best-by-XIRR configurations were not selected prospectively.
                for strategy, candidate in [("fixed_best_AP_descriptive", ranking.iloc[0].candidate),
                                           ("fixed_best_XIRR_descriptive", ranking.sort_values(["delta_xirr_pp", "AP0"], ascending=False).iloc[0].candidate)]:
                    frame = pd.DataFrame(dict(strategy=strategy, actual=target.loc[fixed.index], p0=fixed[candidate],
                                              alert=fixed_alerts[candidate], baseline_p0=baseline, members=candidate))
                    outer = pd.concat([outer, frame])
                fixed_long = pd.concat([fixed.stack().rename("p0"), fixed_alerts.stack().rename("alert")], axis=1)
                fixed_long.index.names = ["date", "candidate"]
                fixed_long.to_csv(out / f"fixed_predictions_{panel}_{h}_{internal_start}.csv.gz")
                cuts.rename_axis("origin").to_csv(out / f"fixed_cutoffs_{panel}_{h}_{internal_start}.csv")
            if recipe == "legacy":
                chosen = pd.read_csv(historical / "development_winners.csv").set_index("horizon").loc[h]
                previous = pd.read_csv(historical / "selected_predictions.csv.gz", parse_dates=["date"])
                frame = previous.loc[previous.horizon.eq(h) & previous.features.eq(chosen.features) &
                                     previous.oversampling.eq(chosen.oversampling) & previous.model.eq(chosen.model)].set_index("date").loc["2005":"2020"]
                assert len(frame) == 192
                frame = frame.assign(strategy="historical_fixed_2005", baseline_p0=baseline.loc[frame.index],
                                     members=str(chosen.model) + " " + chosen.params)
                outer = pd.concat([outer, frame])
            if panel == "archive" and internal_start == 1982:
                folds, _ = make_folds(values, target, h, "previous", years=range(1995, end + 1))
                template = build_classifier(DEFAULT_MODEL, **model_parameters())
                official = pd.concat([predict_fold(template, {}, DEFAULT_MODEL, fold, True)[0] for fold in folds])
                outer = pd.concat([outer, official.assign(strategy="official_lightgbm", baseline_p0=baseline, members="official")])
            all_signals.append(tag(outer.rename_axis("date").reset_index(), **label))
            for strategy, frame in outer.groupby("strategy"):
                frame = frame.sort_index()
                periods = {"1995-2020": frame.loc[:COMMON_END], "2005-2020": frame.loc["2005":COMMON_END]}
                if end == 2022:
                    periods["1995-2022"] = frame
                if strategy == "historical_fixed_2005":
                    periods = {"2005-2020": frame}
                if strategy.startswith("annual") and frame.fallback.notna().all():
                    active = frame.loc[:COMMON_END].loc[~frame.loc[:COMMON_END, "fallback"].astype(bool)]
                    if len(active):
                        periods["activated-2020"] = active
                for period, subframe in periods.items():
                    result, ledger = summarize(subframe, close, h)
                    all_summary.append(dict(**label, strategy=strategy, period=period, **result))
                    if period in ("1995-2020", "2005-2020"):
                        for item in sensitivity(subframe, close, h):
                            all_sensitivity.append(dict(**label, strategy=strategy, period=period, **item))
                    if period == "1995-2020":
                        ledger.to_csv(out / f"portfolio_{panel}_{h}_{internal_start}_{recipe}_{strategy}.csv.gz")
                for lo in range(1995, min(end, 2020) + 1, 5):
                    subframe = frame.loc[str(lo):str(min(lo + 4, 2020))]
                    if len(subframe):
                        result, _ = summarize(subframe, close, h)
                        all_blocks.append(dict(**label, strategy=strategy, period=f"{lo}-{min(lo + 4, 2020)}", **result))
            # Explicit DCA control on each calendar; prediction score is the historical prevalence.
            if recipe == "full":
                for period, start_date, stop in [("1995-2020", EXTERNAL_START, COMMON_END), ("2005-2020", "2005-01-31", COMMON_END),
                                                 *([("1995-2022", EXTERNAL_START, "2022-12-31")] if end == 2022 else [])]:
                    dates = baseline.loc[start_date:stop].index
                    frame = pd.DataFrame(dict(actual=target.loc[dates], p0=baseline.loc[dates], alert=False, baseline_p0=baseline.loc[dates]))
                    result, ledger = summarize(frame, close, h)
                    expected = {"1995-2020":445.9907, "2005-2020":332.0114, "1995-2022":418.7370}[period]
                    assert abs(result["roi_pct"] - expected) < 0.0001, (period, result["roi_pct"])
                    all_summary.append(dict(**label, strategy="DCA_prevalence", period=period, **result))
    tables = {
        "ranking": pd.concat(all_ranking, ignore_index=True), "annual_decisions": pd.concat(all_decisions, ignore_index=True),
        "annual_alternatives": pd.concat(all_alternatives, ignore_index=True), "outer_signals": pd.concat(all_signals, ignore_index=True),
        "comparison": pd.DataFrame(all_summary), "blocks": pd.DataFrame(all_blocks), "sensitivity": pd.DataFrame(all_sensitivity),
    }
    suffix = "" if args.panel == "both" and set(args.only) == set(HORIZONS) else f"_{args.panel}_{'-'.join(map(str,args.only))}"
    finalize(tables, out, suffix)


if __name__ == "__main__":
    main()
