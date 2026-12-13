"""Compare development anomaly models and nested OCSVM tuning on the frozen folds."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from itertools import combinations, product
import json
from importlib.metadata import version
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import OneClassSVM
from threadpoolctl import threadpool_limits

import experiment_baseline_diagnostics as baseline
import experiment_feature_scaling as scaling
from compare_unsupervised import _build_models, _score_model
from experiment_model_comparison_ae import AESettings, contribution_ratios, fit_autoencoder
from preprocess import BASE_FEATURES

ROOT = Path(__file__).resolve().parent
DESTINATION = Path("artifacts/experiments/exp005_006")
CONFIGS = ("A0", "A5")
NUS = (0.01, 0.03, 0.05, 0.1)
GAMMAS = ("scale", 0.01, 0.05, 0.1, 0.2, 0.5, 1.0)
INNER_FOLDS = 3
INNER_AP_MARGIN = 0.001
SEEDS = baseline.SEEDS
KEYS = ["variant", "seed", "fold"]
METRICS = scaling.METRICS
TARGET = baseline.TARGET
TRACE = [*scaling.IDENTITY, "Type", TARGET]
BASE_MODELS = ("isolation_forest", "lof", "pca")
DEFAULT = "ocsvm_default"
TUNED = "ocsvm_tuned"
FIXED = ("ocsvm_gamma_a0", "ocsvm_gamma_0125")
DEFAULT_GROUP = (DEFAULT, *BASE_MODELS, "ae01")
AE_GROUP = ("ae01", "ae02")
REFERENCE_HASHES = {
    "fold_metrics.csv": "b71a39b81e8201273c2d79d92c7d2c6f47e1442ac06f6eb9876712e3dbbda1d6",
    "oof_scores.csv": "581430aabe565a1fc3d2fba3ee9f840ac8f54d49c9655a7686c69b96e16abb0d",
}
REFERENCE_NAMES = (*REFERENCE_HASHES, "summary.json", "aggregate_metrics.csv", "paired_deltas.csv",
                   "type_metrics.csv", "feature_correlations.csv", "comparison.png", "report.md")


def _prepare(variant, train, evaluation):
    prep = scaling._preprocessor(variant)
    return (prep.fit_transform(train[BASE_FEATURES]), prep.transform(evaluation[BASE_FEATURES]))


def _fit_model(name, train, held, *, nu=0.05, gamma="scale", model_seed=42):
    if name.startswith("ocsvm"):
        model = OneClassSVM(kernel="rbf", nu=nu, gamma=gamma)
        score_name = "one_class_svm"
    else:
        model = _build_models()[name]
        if name == "isolation_forest":
            model.set_params(random_state=model_seed)
        score_name = name
    start = perf_counter()
    model.fit(train)
    fit_seconds = perf_counter() - start
    if getattr(model, "fit_status_", 0) != 0:
        raise RuntimeError(f"{name} did not converge")
    start = perf_counter()
    score = _score_model(score_name, model, held)
    return score, getattr(model, "_gamma", None), fit_seconds, perf_counter() - start


def _select(tuning):
    group = tuning.groupby(["grid", "nu", "gamma"], sort=False).agg(
        inner_ap=("ap", "mean"), inner_ap_std=("ap", "std"),
        inner_f2=("f2", "mean"), inner_precision=("precision_at_k", "mean"),
        inner_recall=("recall_at_k", "mean"),
    ).reset_index()
    best_ap = group.inner_ap.max()
    close = group.loc[group.inner_ap.ge(best_ap - INNER_AP_MARGIN)]
    chosen = close.sort_values(["inner_f2", "inner_ap_std", "inner_ap", "grid"],
                               ascending=[False, True, False, True]).iloc[0].to_dict()
    chosen.update(best_inner_ap=float(best_ap), inner_ap_gap=float(best_ap - chosen["inner_ap"]),
                  short_list_size=len(close))
    return chosen


def _gamma(value):
    return "scale" if value == "scale" else float(value)


def _tune(variant, train, split_seed):
    """Fit the complete inner grid using only outer training rows."""
    start = perf_counter()
    labels = train[TARGET]
    splitter = StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=split_seed)
    trials = []
    for inner_fold, (fit, check) in enumerate(splitter.split(train, labels), start=1):
        validation = train.iloc[check]
        before = perf_counter()
        x, y = _prepare(variant, train.iloc[fit], validation)
        prepare_seconds = perf_counter() - before
        for grid, (nu, gamma) in enumerate(product(NUS, GAMMAS)):
            scores, effective_gamma, fit_seconds, score_seconds = _fit_model(
                TUNED, x, y, nu=nu, gamma=gamma)
            frame = validation.assign(score=scores)
            candidates = baseline._top_candidates(frame)
            trials.append({"grid": grid, "inner_fold": inner_fold, "inner_seed": split_seed,
                           "fit_rows": len(x), "nu": nu, "gamma": str(gamma),
                           "effective_gamma": effective_gamma, "fit_seconds": fit_seconds,
                           "score_seconds": score_seconds, "preprocess_seconds_shared": prepare_seconds,
                           **baseline._metrics(frame[TARGET], frame.score, candidates)})
    table = pd.DataFrame(trials)
    chosen = _select(table)
    table["selected"] = table.grid.eq(chosen["grid"])
    chosen.update(inner_seed=split_seed, grid_candidates=len(NUS) * len(GAMMAS),
                  inner_fits=len(table), search_seconds=perf_counter() - start)
    return table, chosen


def _candidate_mask(held, scores):
    return baseline._top_candidates(held.assign(score=scores))


def _jaccard(mask_a, mask_b):
    union = np.count_nonzero(mask_a | mask_b)
    return np.count_nonzero(mask_a & mask_b) / union if union else 1.0


def _stability_table(key, held, masks, scheme):
    rows = []
    for model, predictions in masks.items():
        for left, right in combinations(SEEDS, 2):
            a, b = predictions[left], predictions[right]
            rows.append({**key, "model": model, "scheme": scheme, "seed_a": left, "seed_b": right,
                         "eval_rows": len(held), "intersection": int(np.count_nonzero(a & b)),
                         "union": int(np.count_nonzero(a | b)), "jaccard": _jaccard(a, b)})
    return rows


def _subsample_stability(variant, train, held, split_seed, settings):
    masks = {name: {} for name in [*settings, "lof", "pca"]}
    for seed in SEEDS:
        rng = np.random.default_rng(split_seed * 100 + seed)
        positions = np.sort(rng.choice(len(train), size=int(0.9 * len(train)), replace=False))
        x, y = _prepare(variant, train.iloc[positions], held)
        for model, runs in masks.items():
            score, *_ = _fit_model(model, x, y, **settings.get(model, {}))
            runs[seed] = _candidate_mask(held, score)
    return masks


def _outer(variant, seed, fold, train, held, gamma_a0, ae_settings=AESettings()):
    start = perf_counter()
    key = {"variant": variant, "seed": seed, "fold": fold}
    split_seed = seed * 100 + fold
    tuning, chosen = _tune(variant, train, split_seed)
    tuning = tuning.assign(**key)
    before = perf_counter()
    x, y = _prepare(variant, train, held)
    preprocess_seconds = perf_counter() - before
    config = {
        DEFAULT: {},
        FIXED[0]: {"gamma": gamma_a0},
        FIXED[1]: {"gamma": 0.125},
        TUNED: {"gamma": _gamma(chosen["gamma"]), "nu": chosen["nu"]},
    }
    measurements, oof, ae_errors, ae_history = [], [], [], []
    stochastic = {model: {} for model in ("isolation_forest", *AE_GROUP)}

    def measure(name, run_seed, score, fit_rows, fit_seconds, score_seconds, params,
                prep_seconds=0.0, effective_gamma=None):
        flags = _candidate_mask(held, score)
        id_key = {**key, "model": name, "run_seed": run_seed}
        oof.append(held[TRACE].assign(**id_key, score=score, candidate=flags))
        measurements.append({**id_key, "fit_rows": fit_rows, "n_features": x.shape[1],
                             "preprocess_seconds": prep_seconds, "fit_seconds": fit_seconds,
                             "score_seconds": score_seconds,
                             "runtime_seconds": prep_seconds + fit_seconds + score_seconds,
                             "nu": params.get("nu"), "gamma": params.get("gamma"),
                             "effective_gamma": effective_gamma,
                             **baseline._metrics(held[TARGET], pd.Series(score, index=held.index),
                                                 flags)})
        return flags

    for model in (*config, *BASE_MODELS):
        params = config.get(model, {})
        score, effective, fit_time, score_time = _fit_model(model, x, y, **params)
        applied = {"nu": params.get("nu", 0.05), "gamma": params.get("gamma", "scale")} if model in config else {}
        run_seed = 42 if model == "isolation_forest" else 0
        flags = measure(model, run_seed, score, len(x), fit_time, score_time, applied,
                        prep_seconds=preprocess_seconds, effective_gamma=effective)
        if model == TUNED:
            chosen["outer_effective_gamma"] = effective
        if model == "isolation_forest":
            stochastic[model][run_seed] = flags
            for another in SEEDS[1:]:
                score, *_ = _fit_model(model, x, y, model_seed=another)
                stochastic[model][another] = _candidate_mask(held, score)

    ae_training = {"ae01": train[BASE_FEATURES], "ae02": train.loc[train[TARGET].eq(0), BASE_FEATURES]}
    for model, eligible in ae_training.items():
        for init_seed in SEEDS:
            errors, names, history, fit_time, score_time = fit_autoencoder(
                eligible, held[BASE_FEATURES], variant, init_seed, split_seed, ae_settings)
            scores = errors.mean(axis=1)
            id_key = {**key, "model": model, "run_seed": init_seed}
            flags = measure(model, init_seed, scores, len(eligible), fit_time, score_time, {})
            stochastic[model][init_seed] = flags
            ae_history.extend({**id_key, **entry} for entry in history)
            ratios = contribution_ratios(errors)
            columns = {f"{feature}__squared_error": errors[:, i] for i, feature in enumerate(names)}
            columns.update({f"{feature}__share": ratios[:, i] for i, feature in enumerate(names)})
            ae_errors.append(held[["UID", "source_row"]].assign(**id_key, **columns))

    stability = _stability_table(key, held, stochastic, "full_training_rng_seed")
    subsets = _subsample_stability(variant, train, held, split_seed, config)
    stability.extend(_stability_table(key, held, subsets, "90pct_training_subsample"))
    chosen["outer_task_seconds"] = perf_counter() - start
    return {"tuning_results": tuning, "selected_parameters": pd.DataFrame([{**key, **chosen}]),
            "fold_metrics": pd.DataFrame(measurements), "oof_scores": pd.concat(oof, ignore_index=True),
            "ae_training_history": pd.DataFrame(ae_history),
            "ae_feature_errors": pd.concat(ae_errors, ignore_index=True),
            "candidate_stability": pd.DataFrame(stability)}


def _inputs(root):
    common, first = scaling._inputs(root)
    second = {name: root / scaling.DESTINATION / name for name in REFERENCE_NAMES}
    return common, first, second


def _verify_baselines(folds, scores, previous_folds, previous_scores):
    comparisons = ["fit_rows", "n_features", "rows", "positives", "candidates",
                   *METRICS, "tp", "fp", "fn", "tn"]
    actual = folds.loc[folds.model.eq(DEFAULT)].set_index(KEYS).sort_index()
    expected = previous_folds.set_index(KEYS).sort_index()
    if (not actual.index.equals(expected.index)
            or not np.allclose(actual[comparisons], expected[comparisons], atol=1e-10, rtol=0)
            or not np.allclose(actual.effective_gamma, expected.gamma, atol=1e-14, rtol=0)):
        raise ValueError("A0/A5 fold metrics or gamma differ from EXP-003/004")
    keys = [*KEYS, "UID"]
    actual = scores.loc[scores.model.eq(DEFAULT)].set_index(keys).sort_index()
    expected = previous_scores.set_index(keys).sort_index()
    trace = ["split", "source_row", "Type", TARGET, "candidate"]
    if not actual.index.equals(expected.index) or not actual[trace].equals(expected[trace]):
        raise ValueError("A0/A5 held rows or candidates differ from EXP-003/004")
    difference = (actual.score - expected.score).abs()
    if difference.max() > 1e-10:
        raise ValueError("A0/A5 scores differ from EXP-003/004")
    return {name: float(value) for name, value in difference.groupby("variant").max().items()}


def _jobs_for(manifest, frame, gamma_a0):
    development = frame.set_index("UID", drop=False).rename_axis(None)
    for (seed, fold), rows in manifest.groupby(scaling.KEYS, sort=True):
        train = development.loc[~development.index.isin(rows.UID)]
        held = development.loc[rows.UID]
        for variant in CONFIGS:
            yield variant, int(seed), int(fold), train, held, gamma_a0


def _publish(output, tables, summary, before, monitor):
    from experiment_model_comparison_report import render, write_plot

    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.with_name(f".{output.name}.lock")
    lock.mkdir()
    try:
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Output already exists: {output}")
        with TemporaryDirectory(prefix=".exp005-006-", dir=output.parent) as temp:
            stage = Path(temp) / "result"
            stage.mkdir()
            monitor.stage = stage
            for name, table in tables.items():
                formats = {"float_format": "%.7g"} if name == "ae_feature_errors" else {}
                table.to_csv(stage / f"{name}.csv", index=False, **formats)
            write_plot(tables["aggregate_metrics"], stage / "comparison.png")
            if before != scaling._sha_snapshot(before):
                raise RuntimeError("A permitted input or prior experiment artifact changed")
            expected = {path.relative_to(monitor.root).as_posix() for path in before}
            if monitor.denied or monitor.reads != expected:
                raise RuntimeError("Unexpected file-access audit results")
            summary["integrity"] = {"inputs_and_reference_unchanged": True,
                                    "protected_open_attempts": 0,
                                    "allowed_artifact_reads": sorted(monitor.reads)}
            (stage / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                                encoding="utf-8")
            (stage / "report.md").write_text(render(summary, tables), encoding="utf-8")
            stage.rename(output)
    finally:
        lock.rmdir()


def run(root=ROOT, jobs=1):
    """Run the frozen development comparison and atomically publish a new result directory."""
    from experiment_model_comparison_report import summarize

    root = Path(root).resolve()
    output = root / DESTINATION
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}")
    common, first, second = _inputs(root)
    paths = [*common.values(), *first.values(), *second.values()]
    if any(path.resolve() != path for path in [*paths, output]):
        raise ValueError("Experiment paths cannot be redirected")
    monitor = baseline._AccessAudit(root, paths)
    sys.addaudithook(monitor)
    try:
        before = scaling._sha_snapshot(paths)
        for reference, hashes in ((first, scaling.REFERENCE_HASHES), (second, REFERENCE_HASHES)):
            for name, expected in hashes.items():
                if before[reference[name]] != expected:
                    raise ValueError(f"Earlier experiment SHA-256 mismatch: {reference[name].name}")
        splits, _, _ = baseline._load_inputs(common, {n: before[p] for n, p in common.items()})
        frame = pd.concat(splits.values(), ignore_index=True)
        manifest = pd.read_csv(first["fold_manifest.csv"])
        scaling._validate_manifest(manifest, frame)
        folds = pd.read_csv(second["fold_metrics.csv"], float_precision="round_trip")
        folds = folds.loc[folds.variant.isin(CONFIGS)]
        gamma_a0 = float(folds.loc[folds.variant.eq("A0") & folds.seed.eq(42) & folds.fold.eq(1), "gamma"].item())
        prior_scores = pd.read_csv(second["oof_scores.csv"], float_precision="round_trip")
        prior_scores = prior_scores.loc[prior_scores.variant.isin(CONFIGS)]
        import torch
        start = perf_counter()
        with (threadpool_limits(limits=1), joblib.parallel_config(backend="loky", inner_max_num_threads=1)):
            results = joblib.Parallel(n_jobs=jobs, max_nbytes=None, verbose=8)(
                joblib.delayed(_outer)(*arguments) for arguments in _jobs_for(manifest, frame, gamma_a0))
        elapsed = perf_counter() - start
        tables = {key: pd.concat([result[key] for result in results], ignore_index=True)
                  for key in results[0]}
        matches = _verify_baselines(tables["fold_metrics"], tables["oof_scores"], folds, prior_scores)
        tables.update(summarize(tables))
        summary = {
            "settings": {"outer_seeds": SEEDS, "outer_folds": baseline.FOLDS, "inner_folds": INNER_FOLDS,
                         "configurations": CONFIGS, "nu_grid": NUS, "gamma_grid": GAMMAS,
                         "inner_selection": "AP within 0.001 of best; then highest mean F2, lowest AP SD, highest AP, grid order",
                         "inner_split_seed": "100 * outer seed + outer fold",
                         "candidate_fraction": baseline.CANDIDATE_FRACTION,
                         "candidate_order": "ceil(0.05 * n), score descending, UID ascending",
                         "fixed_gamma_a0": gamma_a0, "fixed_gamma_a0_source": "EXP-003/004 A0 seed=42 fold=1",
                         "fixed_gamma_second": 0.125, "fixed_nu": 0.05,
                         "autoencoder": {**asdict(AESettings()), "device": "cpu", "init_seeds": SEEDS,
                                         "architecture": "d-8-4-8-d, ReLU except linear output"},
                         "stability_subsample_fraction": 0.90, "jobs": jobs},
            "baseline_max_abs_oof_score_difference": matches,
            "nested_total_fits": int(tables["selected_parameters"].inner_fits.sum()),
            "outer_evaluation_rows": len(tables["fold_metrics"]),
            "elapsed_seconds": elapsed,
            "input_and_reference_sha256": {p.relative_to(root).as_posix(): h for p, h in before.items()},
            "environment": {"python": platform.python_version(), "platform": platform.platform(),
                            "torch": str(torch.__version__), "device": "cpu",
                            **{name: version(name) for name in
                               ("numpy", "pandas", "scikit-learn", "scipy", "matplotlib", "joblib")}},
            "failures": [],
            "unverified": ["independent field generalization", "physical root causes",
                           "cross-platform reproducibility"],
            "operational_decision": "retain_existing_configuration",
        }
        _publish(output, tables, summary, before, monitor)
        return summary
    finally:
        monitor.active = False


def main():
    """Run without modifying any frozen model or prior result."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1, help="parallel outer model jobs")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    run(jobs=args.jobs)
    print(ROOT / DESTINATION)


if __name__ == "__main__":
    main()
