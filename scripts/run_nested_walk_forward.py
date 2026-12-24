"""Generate and checkpoint annual candidate predictions for the nested study."""

import argparse
import hashlib
import json
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterGrid
from threadpoolctl import threadpool_limits

from models.src.config import DATA_DIR, MODELS_DIR
from models.src.nested_walk_forward import prepare_annual_fold, predict_annual
from scripts.compare_ensembles import MODELS, build_models, create_targets, load_raw_dataset
from scripts.compare_full_grid import FEATURE_SETS, GRIDS, HORIZONS, make_folds, predict_fold, prepare_grid_values
from scripts.run_reference_backtest import ARCHIVED_FEATURES, load_reference_inputs

ROOT = MODELS_DIR.parent
HISTORICAL = ROOT.parent / "estudio-oversampling/grid-multihorizonte-erp-corregido"
OUTPUT = MODELS_DIR / "backtest/nested/annual-1995-2020-v1"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def historic_signature(path):
    source = path / "source"
    files = [source / "scripts/compare_full_grid.py", source / "scripts/compare_ensembles.py",
             source / "models/reference/archived_features.csv", *sorted((source / "models/data").glob("*.csv")),
             *sorted((source / "models/src").glob("*.py"))]
    digest = hashlib.sha256()
    for file in files:
        digest.update(file.name.encode())
        digest.update(file.read_bytes())
    expected = json.loads((path / "manifest.json").read_text())
    assert digest.hexdigest() == expected["sha256"], "Historical fingerprint differs"
    for file in files[2:]:
        if "data" in file.parts or file.name == "archived_features.csv":
            assert sha(file) == sha(ROOT / file.relative_to(source)), f"Input differs: {file}"
    return expected


def load_inputs():
    close, target36, archive = load_reference_inputs(pd.Timestamp("2022-12-31"))
    archive_full = pd.read_csv(ARCHIVED_FEATURES, index_col="fecha", parse_dates=True)
    raw = load_raw_dataset()
    monthly = close.resample("ME").last().loc[:"2025-12"]
    inputs = {}
    for h in HORIZONS:
        last = 2022 if h == 36 else 2020
        target = create_targets(monthly.to_frame(), h).target.loc["1962":str(last)].astype(int)
        assert target.index.equals(pd.date_range("1962-01-31", f"{last}-12-31", freq="ME"))
        pd.testing.assert_series_equal(target.loc[:"2020"], create_targets(raw, h).target.loc["1962":"2020"].astype(int), check_names=False, check_freq=False)
        values = prepare_grid_values(raw, archive_full, h, historical_levels=True)
        inputs["hybrid", h] = (values, target)
    pd.testing.assert_series_equal(target36, inputs["hybrid", 36][1], check_names=False, check_freq=False)
    inputs["archive", 36] = (archive, target36)
    return close, inputs


def stem(panel, horizon, policy, sampling, name):
    return f"{panel}_h{horizon}_{policy}_{int(sampling)}_{name}"


def atomic_npz(path, **arrays):
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def train_group(panel, h, policy, sampling, name, full_folds, legacy_folds, out):
    key = stem(panel, h, policy, sampling, name)
    path = out / "checkpoints" / f"{key}.npz"
    if path.exists():
        return key, "cached"
    template = build_models()[name]
    template.set_params(**{k: 1 for k in template.get_params() if k.split("__")[-1] == "n_jobs"})
    grid = list(ParameterGrid(GRIDS[name]))
    dates = np.concatenate([f[2].index.to_numpy() for f in full_folds])
    p0, trees, reasons, legacy_p0, legacy_alert, legacy_val = [], [], [], [], [], []
    with threadpool_limits(limits=1):
        for params in grid:
            results = [predict_annual(template, params, name, f, sampling) for f in full_folds]
            p0.append(np.concatenate([r[0] for r in results]))
            trees.append([r[1] for r in results])
            reasons.append([r[2] for r in results])
            legacy = [predict_fold(template, params, name, f, sampling) for f in legacy_folds]
            if legacy:
                legacy_p0.append(np.concatenate([r[0].p0.to_numpy() for r in legacy]))
                legacy_alert.append(np.concatenate([r[0].alert.to_numpy() for r in legacy]))
                legacy_val.append(np.concatenate([r[1].to_numpy() for r in legacy]))
    assert np.isfinite(p0).all() and (np.asarray(p0) >= 0).all() and (np.asarray(p0) <= 1).all()
    atomic_npz(path, dates=dates, p0=p0, trees=trees, reasons=reasons,
               legacy_dates=np.concatenate([f[-1].index.to_numpy() for f in legacy_folds]) if legacy_folds else [],
               legacy_val_dates=np.concatenate([f[5].index.to_numpy() for f in legacy_folds]) if legacy_folds else [],
               legacy_val_lengths=[len(f[5]) for f in legacy_folds],
               legacy_p0=legacy_p0, legacy_alert=legacy_alert, legacy_val=legacy_val)
    return key, "completed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--historical", type=Path, default=HISTORICAL)
    args = parser.parse_args()
    out = args.out_dir.resolve()
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    historical = historic_signature(args.historical)
    files = [*sorted(DATA_DIR.glob("*.csv")), ARCHIVED_FEATURES,
             ROOT / "models/src/nested_walk_forward.py", ROOT / "models/src/walk_forward.py",
             ROOT / "scripts/compare_full_grid.py", ROOT / "scripts/compare_ensembles.py",
             Path(__file__), ROOT / "models/src/features.py", ROOT / "models/src/config.py",
             ROOT / "models/src/data_loader.py", ROOT / "models/src/tuning.py"]
    manifest = dict(code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                    inputs={str(p.relative_to(ROOT)): sha(p) for p in files}, historical=historical,
                    historical_path=str(args.historical.resolve()), grids=GRIDS, horizons=HORIZONS,
                    training_start="1962-01", internal_start="1982-01", archive_early_start="1972-01",
                    external_start="1995-01", common_end="2020-12", extension_36="2022-12",
                    threshold_percentiles=[80, 90, 95], min_history=120, min_each_class=10,
                    seed=42, valuation="2026-01-02", contribution=100, fee_bps=0, cash_rate=0,
                    versions={p: version(p) for p in ("pandas", "numpy", "scipy", "scikit-learn", "xgboost", "lightgbm")})
    # Normalize tuples to JSON lists so retries compare like-for-like.
    manifest = json.loads(json.dumps(manifest))
    manifest_path = out / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("Training inputs changed; use a different run directory")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    close, inputs = load_inputs()
    old_audit = pd.read_csv(args.historical / "feature_audit.csv", parse_dates=["origin"])
    tasks, audit = [], []
    # Pilot first, then 36-month hybrid, then the remaining horizons.
    keys = [("archive", 36), ("hybrid", 36)] + [("hybrid", h) for h in HORIZONS if h != 36]
    for panel, h in keys:
        values, target = inputs[panel, h]
        start = 1972 if panel == "archive" else 1982
        end = target.index[-1].year
        for policy in (("previous",) if panel == "archive" else FEATURE_SETS):
            folds = [prepare_annual_fold(values, target, h, policy, year) for year in range(start, end + 1)]
            legacy = []
            if panel == "hybrid":
                # Check that the actual historical folds agree, then train only the missing years.
                _, checked = make_folds(values, target, h, policy)
                expected = old_audit.loc[old_audit.horizon.eq(h) & old_audit.features.eq(policy)]
                assert [entry["columns"] for entry in checked] == expected["columns"].tolist(), (h, policy)
                assert [entry["origin"] for entry in checked] == expected.origin.tolist()
                legacy, _ = make_folds(values, target, h, policy, years=range(2000, 2005))
            for fold in folds:
                x, y, xt, xe, ye, xv, yv = fold
                audit.append(dict(panel=panel, horizon=h, features=policy, origin=xt.index[0],
                                  train_rows=len(y), train_end=y.index[-1], train_n0=int(y.eq(0).sum()),
                                  columns=json.dumps(list(x)), early_columns=json.dumps(list(xe)),
                                  early_fit_end=ye.index[-1] if len(ye) else None,
                                  early_validation_start=yv.index[0], early_validation_end=yv.index[-1]))
            tasks.extend((panel, h, policy, s, m, folds, legacy, out) for s in (False, True) for m in MODELS)
    pd.DataFrame(audit).to_csv(out / "fit_audit.csv", index=False)
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(train_group, *t) for t in tasks]
        for i, future in enumerate(as_completed(futures), 1):
            print(f"{i}/{len(tasks)} {future.result()}", flush=True)
    (out / "training_complete.json").write_text(json.dumps({"groups": len(tasks)}), encoding="utf-8")
    print(f"Training complete: {out}", flush=True)


if __name__ == "__main__":
    main()
