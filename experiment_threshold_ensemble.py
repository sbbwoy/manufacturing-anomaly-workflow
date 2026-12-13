"""Run development candidate budget and ensemble experiments on frozen A5 folds."""
from __future__ import annotations

import argparse
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import experiment_baseline_diagnostics as baseline
import experiment_feature_scaling as scaling
import experiment_model_comparison as models
import experiment_threshold_ensemble_core as core
from preprocess import NUMERIC

ROOT = Path(__file__).resolve().parent
DESTINATION = Path("artifacts/experiments/exp007_008")
PRIOR_NAMES = ("summary.json", "tuning_results.csv", "selected_parameters.csv", "fold_metrics.csv",
               "aggregate_metrics.csv", "paired_deltas.csv", "type_metrics.csv", "oof_scores.csv",
               "ae_training_history.csv", "ae_feature_errors.csv", "candidate_stability.csv",
               "comparison.png", "report.md")
REFERENCE_HASHES = {
    "oof_scores.csv": "84b4749d9d3529928a1b147b1b7855506fbf86127c695a4b10521e57f55cb798",
    "selected_parameters.csv": "525cc920c3feab9bac223062b70a314d2476d42919451ecbee68f425644eea4b",
    "tuning_results.csv": "5f175db3ccefa436be108ea2206d45c0a885c6ab876cf12cb17a939ba4be7bcc",
    "ae_feature_errors.csv": "442ab68a1f360ca2a23f9121ff3b6b28cac31d60da174489a8ae908250657128",
}
TARGET_BASELINE = {"ap": 0.4065, "precision_at_k": 0.3275, "recall_at_k": 0.4836,
                   "f2": 0.4415, "fpr": 0.0348}
TRACE = ["split", "source_row", "Type", baseline.TARGET]
RUNS = {
    core.PRIMARY: ("A5", models.TUNED, (0,)), core.A0: ("A0", models.DEFAULT, (0,)),
    core.A5: ("A5", models.DEFAULT, (0,)), "iforest": ("A5", "isolation_forest", (42,)),
    "pca": ("A5", "pca", (0,)), "lof": ("A5", "lof", (0,)),
    "ae01": ("A5", "ae01", baseline.SEEDS),
}


def _paths(root):
    common, first, second = models._inputs(root)
    third = {name: root / models.DESTINATION / name for name in PRIOR_NAMES}
    return common, first, second, third


def align_oof(manifest, frame, saved):
    """Validate keys and tracking against the frozen fold manifest before aligning."""
    expected = (manifest.merge(frame[["UID", "Type", baseline.TARGET]], on="UID",
                               validate="many_to_one")
                .set_index(core.KEYS).sort_index())
    aligned = {}
    for label, (variant, name, seeds) in RUNS.items():
        model = saved[saved.variant.eq(variant) & saved.model.eq(name)]
        if set(model.run_seed) != set(seeds):
            raise ValueError(f"{label}: OOF initialization seeds differ")
        repeated = []
        for seed in seeds:
            run = model[model.run_seed.eq(seed)].set_index(core.KEYS).sort_index()
            if (not run.index.equals(expected.index) or not run[TRACE].equals(expected[TRACE])
                    or not np.isfinite(run.score).all()):
                raise ValueError(f"{label}: OOF rows, tracking, or scores differ")
            for _, group in run.groupby(level=["seed", "fold"], sort=True):
                expected_candidates = core.top_mask(group.index.get_level_values("UID"), group.score, 0.05)
                if not np.array_equal(expected_candidates, group.candidate):
                    raise ValueError(f"{label}: scores do not reproduce high-tail UID candidate order")
            repeated.append(run.score.to_numpy())
        aligned[label] = np.mean(repeated, axis=0) if len(repeated) > 1 else repeated[0]
    return expected, pd.DataFrame(aligned, index=expected.index)


def _ae_errors(path, expected, raw):
    columns = {f"numeric__{name}__squared_error": name for name in NUMERIC}
    data = pd.read_csv(path, usecols=[*core.KEYS, "source_row", "variant", "model", "run_seed", *columns])
    data = data.loc[data.variant.eq("A5") & data.model.eq("ae01")]
    frames = []
    for seed in baseline.SEEDS:
        part = data.loc[data.run_seed.eq(seed)].set_index(core.KEYS).sort_index()
        if not part.index.equals(expected.index) or not part.source_row.equals(expected.source_row):
            raise ValueError(f"AE-01 reconstruction traces differ for seed {seed}")
        values = part[list(columns)].to_numpy()
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Nonfinite or negative AE reconstruction errors")
        frames.append(values)
    averaged = pd.DataFrame(np.mean(frames, axis=0), index=expected.index, columns=NUMERIC)
    if not np.allclose(averaged.mean(axis=1), raw.ae01, rtol=8e-7, atol=1e-10):
        raise ValueError("AE-01 error means do not reproduce the saved scores")
    return averaged


def _parameters(tuning, selected, manifest):
    choices = {}
    for (seed, fold), rows in manifest.groupby(["seed", "fold"], sort=True):
        trial = tuning.loc[tuning.variant.eq("A5") & tuning.seed.eq(seed) & tuning.fold.eq(fold)]
        chosen = selected.loc[selected.variant.eq("A5") & selected.seed.eq(seed) & selected.fold.eq(fold)]
        if (len(chosen) != 1 or len(trial) != 84 or not trial.inner_seed.eq(seed * 100 + fold).all()
                or set(trial.inner_fold) != {1, 2, 3} or trial.duplicated(["grid", "inner_fold"]).any()):
            raise ValueError(f"Missing or inconsistent inner trial references for {seed}/{fold}")
        inferred, saved = models._select(trial), chosen.iloc[0]
        if (inferred["grid"], float(inferred["nu"]), models._gamma(inferred["gamma"])) != (
                int(saved.grid), float(saved.nu), models._gamma(saved.gamma)):
            raise ValueError(f"Parameter selection does not reproduce EXP-005 for {seed}/{fold}")
        if (float(saved.nu), models._gamma(saved.gamma)) != (0.03, 0.01):
            raise ValueError("Pinned A5 primary parameters differ from the requested reference")
        choices[seed, fold] = inferred
    return choices


def _tasks(frame, expected, raw, ae, choices):
    indexed = frame.set_index("UID", drop=False).rename_axis(None)
    for (seed, fold), rows in expected.groupby(level=["seed", "fold"], sort=True):
        uid = rows.index.get_level_values("UID")
        train = indexed.loc[~indexed.index.isin(uid)]
        held = indexed.loc[uid]
        scores = raw.loc[(seed, fold)].rename_axis(None)
        errors = ae.loc[(seed, fold)].rename_axis(None)
        yield int(seed), int(fold), train, held, scores, errors, choices[seed, fold]


def _tables(results, third):
    names = results[0]
    tables = {}
    for name in names:
        chunks = [fold[name] for fold in results]
        tables[name] = (pd.concat(chunks, ignore_index=True) if isinstance(chunks[0], pd.DataFrame)
                        else pd.DataFrame.from_records(row for chunk in chunks for row in chunk))
    prev = pd.read_csv(third["candidate_stability.csv"])
    old = prev.loc[
        (prev.variant.eq("A0") & prev.model.eq(models.DEFAULT))
        | (prev.variant.eq("A5") & prev.model.eq("ae01"))].copy()
    old["model"] = old.model.replace({models.DEFAULT: core.A0})
    own = tables["candidate_stability"].assign(variant="A5", source="exp007_008")
    tables["candidate_stability"] = pd.concat([own, old.assign(source="exp006")], ignore_index=True)
    return tables


def _publish_stage(stage, output):
    # Windows file scanning can briefly hold freshly closed output files.
    for attempt in range(7):
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Output already exists: {output}")
        try:
            stage.rename(output)
            return
        except PermissionError as error:
            if getattr(error, "winerror", None) not in {5, 32, 33} or attempt == 6:
                raise
            sleep(0.25 * (attempt + 1))


def _publish(output, tables, summary, before, monitor):
    from experiment_threshold_ensemble_report import render, write_plot

    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.with_name(f".{output.name}.lock")
    lock.mkdir()
    try:
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Output already exists: {output}")
        with TemporaryDirectory(prefix=".exp007-008-", dir=output.parent) as temp:
            stage = Path(temp) / "result"
            stage.mkdir()
            monitor.stage = stage
            for name, table in tables.items():
                table.to_csv(stage / f"{name}.csv", index=False)
            write_plot(tables, stage / "comparison.png")
            if before != scaling._sha_snapshot(before):
                raise RuntimeError("A permitted input or prior artifact changed")
            expected = {path.relative_to(monitor.root).as_posix() for path in before}
            if monitor.denied or monitor.reads != expected:
                raise RuntimeError("Unexpected file-access audit results")
            summary["integrity"] = {"inputs_and_reference_unchanged": True,
                                    "protected_open_attempts": 0,
                                    "allowed_artifact_reads": sorted(monitor.reads)}
            (stage / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                                encoding="utf-8")
            (stage / "report.md").write_text(render(summary, tables), encoding="utf-8")
            _publish_stage(stage, output)
    finally:
        lock.rmdir()


def run(root=ROOT, jobs=1):
    """Run both experiments, refusing tampered inputs and existing result paths."""
    root = Path(root).resolve()
    output = root / DESTINATION
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}")
    common, first, second, third = _paths(root)
    paths = [*common.values(), *first.values(), *second.values(), *third.values()]
    if any(path.resolve() != path for path in [*paths, output]):
        raise ValueError("Experiment paths cannot be redirected")
    monitor = baseline._AccessAudit(root, paths)
    sys.addaudithook(monitor)
    try:
        before = scaling._sha_snapshot(paths)
        for files, pins in ((first, scaling.REFERENCE_HASHES), (second, models.REFERENCE_HASHES),
                            (third, REFERENCE_HASHES)):
            for name, expected in pins.items():
                if before[files[name]] != expected:
                    raise ValueError(f"Prior experiment SHA-256 mismatch: {files[name].name}")
        splits, _, _ = baseline._load_inputs(common, {name: before[path] for name, path in common.items()})
        frame = pd.concat(splits.values(), ignore_index=True)
        manifest = pd.read_csv(first["fold_manifest.csv"])
        scaling._validate_manifest(manifest, frame)
        expected, raw = align_oof(manifest, frame, pd.read_csv(third["oof_scores.csv"]))
        ae = _ae_errors(third["ae_feature_errors.csv"], expected, raw)
        choices = _parameters(pd.read_csv(third["tuning_results.csv"], dtype={"gamma": str}),
                              pd.read_csv(third["selected_parameters.csv"], dtype={"gamma": str}), manifest)
        with (threadpool_limits(limits=1), joblib.parallel_config(backend="loky", inner_max_num_threads=1)):
            results = joblib.Parallel(n_jobs=jobs, max_nbytes=None, verbose=8)(
                joblib.delayed(core.evaluate_fold)(*task) for task in _tasks(frame, expected, raw, ae, choices))
        tables = _tables(results, third)
        baseline_rows = tables["budget_metrics"].loc[lambda x: x.model.eq(core.PRIMARY) & x.budget.eq(0.05)]
        means = {name: float(baseline_rows[name].mean()) for name in TARGET_BASELINE}
        if any(not np.isclose(value, TARGET_BASELINE[name], rtol=0, atol=0.00005)
               for name, value in means.items()):
            raise ValueError("A5 tuned baseline differs from the published metrics")
        summary = {
            "settings": {"outer_seeds": baseline.SEEDS, "outer_folds": baseline.FOLDS,
                         "inner_folds": 3, "candidate_budgets": core.BUDGETS,
                         "candidate_order": "ceil(n * budget), score descending then UID ascending",
                         "ocsvm": {"nu": 0.03, "gamma": 0.01},
                         "ensemble_weights": core.ENSEMBLES, "nested_candidates": core.NESTED,
                         "inner_selection": "AP within 0.001 of best; F2 descending, AP SD and model count ascending, AP descending, ID",
                         "threshold": "upper-tail order statistic of pooled training-only inner OOF, inclusive",
                         "score_direction": "greater indicates more anomalous; rank ties use midrank",
                         "ae01": "mean of three saved raw scores and per-feature errors; no refitting",
                         "stability": "shared 90% outer-training subsamples; outer evaluation rows fixed"},
            "baseline_a5_tuned": means,
            "selected_counts": {k: int(v) for k, v in tables["selected_weights"]
                                .loc[lambda x: x.selected].ensemble.value_counts().sort_index().items()},
            "input_and_reference_sha256": {p.relative_to(root).as_posix(): h for p, h in before.items()},
            "environment": {"python": platform.python_version(), "platform": platform.platform(),
                            **{name: version(name) for name in ("numpy", "pandas", "scikit-learn",
                                                                "scipy", "matplotlib", "joblib")}},
            "operational_decision": "retain_existing_configuration",
            "failures": [],
            "unverified": ["true process anomaly labels", "independent field generalization",
                           "review cost and optimal budget", "causal fault explanation",
                           "training-calibrated AE threshold"],
        }
        _publish(output, tables, summary, before, monitor)
        return summary
    finally:
        monitor.active = False


def main():
    """Run on the pinned project fixtures without modifying previous results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1, help="parallel outer fold jobs")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    run(jobs=args.jobs)
    print(ROOT / DESTINATION)


if __name__ == "__main__":
    main()
