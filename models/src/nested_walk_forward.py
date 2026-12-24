"""Annual expanding fits and selection from matured walk-forward predictions."""

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.base import clone

from models.src.tuning import fit_temporal_classifier, oversample_class_zero
from models.src.walk_forward import mature_index
from scripts.compare_ensembles import probability_quality
from scripts.compare_full_grid import select_features


def prepare_annual_fold(values, target, horizon, policy, year):
    dates = target.loc[str(year)].index
    origin = dates[0]
    train = mature_index(target.index, horizon, origin)
    assert len(dates) == 12 and len(train)
    y = target.loc[train]
    columns = select_features(values.loc[train], y, policy)
    validation = train[-max(1, int(len(train) * 0.2)):]
    fit = mature_index(train, horizon, validation[0])
    early_columns = select_features(values.loc[fit], target.loc[fit], policy)
    assert train[-1] + pd.offsets.MonthEnd(horizon) < origin
    assert not len(fit) or fit[-1] + pd.offsets.MonthEnd(horizon) < validation[0]
    return (
        values.loc[train, columns], y, values.loc[dates, columns],
        values.loc[fit, early_columns], target.loc[fit],
        values.loc[validation, early_columns], target.loc[validation],
    )


def sample_fit(x, y, sampling):
    return oversample_class_zero(x, y) if sampling else (x, y)


def predict_annual(template, params, name, fold, sampling):
    """Use all mature training data, with separately purged XGBoost early stopping."""
    x, y, xt, xe, ye, xv, yv = fold
    if y.nunique() < 2 or not x.shape[1]:
        reason = "single_class" if y.nunique() < 2 else "no_features"
        return np.full(len(xt), y.eq(0).mean()), 0, reason
    model = clone(template).set_params(**params)
    trees, reason = 0, "fit"
    if name == "xgboost":
        if xe.shape[1] and ye.nunique() == 2 and yv.nunique() == 2:
            xe, ye = sample_fit(xe, ye, sampling)
            fit_temporal_classifier(model, xe, ye, xv, yv)
            trees = model.best_iteration + 1
        else:
            trees, reason = 100, "fixed_trees"
        model = clone(template).set_params(**params, n_estimators=trees, early_stopping_rounds=None)
    x, y = sample_fit(x, y, sampling)
    model.fit(x, y)
    return model.predict_proba(xt)[:, list(model.classes_).index(0)], trees, reason


def sufficient_history(actual):
    return len(actual) >= 120 and min(actual.eq(0).sum(), actual.eq(1).sum()) >= 10


def select_candidates(history, actual, groups):
    """Choose family winners, then compare all equally weighted family subsets.

    history contains only available predictions, with candidate IDs as columns.
    groups maps (feature policy, sampling, model family) to candidate IDs.
    """
    if not sufficient_history(actual):
        return None, None, []
    assert history.index.equals(actual.index) and not history.isna().any().any()
    positive = actual.eq(0).to_numpy()
    records = []

    def score(members):
        p0 = history[list(members)].to_numpy().mean(axis=1)
        ap, neg_brier = probability_quality(positive, p0)
        record = (float(ap), float(-neg_brier), tuple(sorted(members)))
        records.append(record)
        return record

    def order(record):
        return (-record[0], record[1], record[2])

    family_winners = {}
    individual = []
    for (policy, sampling, family), ids in sorted(groups.items()):
        winner = min((score((candidate,)) for candidate in ids), key=order)
        individual.append(winner)
        family_winners.setdefault((policy, sampling), []).append(winner[2][0])
    for winners in family_winners.values():
        for size in range(2, len(winners) + 1):
            for members in combinations(winners, size):
                score(members)
    return min(records, key=order), min(individual, key=order), records


def economic_thresholds(history, immediate, delayed):
    """Pick one frozen risk cut per column on completed investment opportunities.

    All choices use identical cash flows and terminal date, so maximizing wealth
    is equivalent to maximizing XIRR whenever the latter exists.
    """
    assert history.index.equals(immediate.index) and immediate.index.equals(delayed.index)
    if history.empty:
        return np.full(history.shape[1], np.inf), np.zeros(history.shape[1], dtype=int)
    p = history.to_numpy()
    best = np.zeros(p.shape[1])
    cuts = np.full(p.shape[1], np.inf)
    alerts = np.zeros(p.shape[1], dtype=int)
    gains = (delayed - immediate).to_numpy()[:, None]
    for percentile in (95, 90, 80):
        cut = np.percentile(p, percentile, axis=0)
        active = p > cut
        n = active.sum(axis=0)
        gain = (active * gains).sum(axis=0)
        better = (gain > best + 1e-10) | ((np.abs(gain - best) <= 1e-10) & (n < alerts))
        best[better], cuts[better], alerts[better] = gain[better], cut[better], n[better]
    return cuts, alerts
