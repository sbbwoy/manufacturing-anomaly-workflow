"""EXP-012 controlled score concentration and nested calibration experiment."""
from __future__ import annotations

import argparse
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import experiment_baseline_diagnostics as baseline
import experiment_calibration_evaluation as evaluation
import experiment_calibration_models as cal
import experiment_domain_anomaly as previous
import experiment_feature_scaling as scaling
import experiment_threshold_ensemble as publishing
from preprocess import BASE_FEATURES, NUMERIC, ProcessFeatures

ROOT = Path(__file__).resolve().parent
DESTINATION = Path("artifacts/experiments/exp012")
PRIOR = ("summary.json", "failure_type_distribution.csv", "failure_type_error_analysis.csv",
         "domain_feature_spec.json", "domain_scores.csv", "domain_correlations.csv", "fold_metrics.csv",
         "aggregate_metrics.csv", "paired_deltas.csv", "selected_configurations.csv",
         "candidate_stability.csv", "candidate_explanations.csv", "comparison.png", "report.md")
PINS = {"domain_scores.csv": "39371562511926df4471f38b8ec42b5b44b80bfbe26ae746ce8ff5480449d6dd",
        "candidate_stability.csv": "fd5f6d1cb6a3d3efdb3e432cd975e9c640f0bbff1c4e31593ca743d7ee31b5f2"}
BASELINES = {evaluation.A5: 0.4065, evaluation.OLD: 0.4608, evaluation.D4: 0.5437}
KEYS = ["seed", "fold", "UID"]


def input_groups(root):
    """The experiment opens only verified development and prior result artifacts."""
    earlier = previous.input_groups(root)
    last = {name: root / previous.DESTINATION / name for name in PRIOR}
    return (*earlier, last)


def _references(path, manifest, frame):
    expected = (manifest.merge(frame[["UID", "Type", baseline.TARGET]], on="UID", validate="many_to_one")
                .set_index(KEYS).sort_index())
    saved = pd.read_csv(path).set_index(KEYS).sort_index()
    trace = ["split", "source_row", "Type", baseline.TARGET]
    if not saved.index.equals(expected.index) or not saved[trace].equals(expected[trace]):
        raise ValueError("EXP-011 UID, fold or tracking mismatch")
    for _, part in saved.groupby(level=["seed", "fold"], sort=True):
        if not np.array_equal(cal.mask(part.index.get_level_values("UID"), part.G0), part.baseline_candidate):
            raise ValueError("EXP-011 scores do not reproduce candidate ordering")
    return saved


def _tasks(frame, saved):
    data = frame.set_index("UID", drop=False).rename_axis(None)
    for (seed, fold), snapshot in saved.groupby(level=["seed", "fold"], sort=True):
        uid = snapshot.index.get_level_values("UID")
        yield (int(seed), int(fold), data.loc[~data.index.isin(uid)], data.loc[uid],
               saved.loc[(seed, fold)].rename_axis(None))


def _tables(results, existing):
    tables = {}
    for name in results[0]:
        if name == "reference_errors":
            continue
        parts = [result[name] for result in results]
        tables[name] = (pd.concat(parts, ignore_index=True) if isinstance(parts[0], pd.DataFrame)
                        else pd.DataFrame.from_records(row for group in parts for row in group))
    earlier = pd.read_csv(existing["candidate_stability.csv"])
    earlier = earlier.loc[earlier.model.eq("NESTED")].assign(model=evaluation.OLD, scheme="exp011_outer_90pct")
    tables["candidate_stability"] = pd.concat([tables["candidate_stability"], earlier], ignore_index=True)
    grouping = ["model", "scope", "type", "budget"]
    measure = [*evaluation.prior.METRICS, "fit_seconds", "score_seconds"]
    long = tables["fold_metrics"].melt(id_vars=grouping, value_vars=measure, var_name="metric")
    tables["aggregate_metrics"] = (long.groupby([*grouping, "metric"], dropna=False).value
                                   .agg(mean="mean", std="std", valid_folds="count").reset_index())
    return tables


def _publish(output, tables, summary, before, monitor, representative):
    from experiment_calibration_report import render, write_plots

    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.with_name(f".{output.name}.lock")
    lock.mkdir()
    try:
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Output already exists: {output}")
        with TemporaryDirectory(prefix=".exp012-", dir=output.parent) as temp:
            stage = Path(temp) / "result"
            stage.mkdir()
            monitor.stage = stage
            geometry = write_plots(tables, stage, representative)
            tables["boundary_diagnostics"] = pd.concat(
                [tables["boundary_diagnostics"], pd.DataFrame(geometry)], ignore_index=True)
            for name, table in tables.items():
                table.to_csv(stage / (name + ".csv"), index=False)
            if before != scaling._sha_snapshot(before):
                raise RuntimeError("A permitted input or prior artifact changed")
            expect = {path.relative_to(monitor.root).as_posix() for path in before}
            if monitor.denied or monitor.reads != expect:
                raise RuntimeError("Unexpected file-access audit results")
            summary["integrity"] = {"inputs_and_reference_unchanged": True,
                                    "protected_open_attempts": 0, "allowed_artifact_reads": sorted(monitor.reads)}
            (stage / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                                encoding="utf-8")
            (stage / "report.md").write_text(render(summary, tables), encoding="utf-8")
            publishing._publish_stage(stage, output)
    finally:
        lock.rmdir()


def run(root=ROOT, jobs=1):
    """Run only on signed development fixtures and refuse existing output paths."""
    root = Path(root).resolve()
    output = root / DESTINATION
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}")
    groups = input_groups(root)
    paths = [path for group in groups for path in group.values()]
    if any(path.resolve() != path for path in [*paths, output]):
        raise ValueError("Experiment paths cannot be redirected")
    common, first, _, _, _, last = groups
    monitor = baseline._AccessAudit(root, paths)
    sys.addaudithook(monitor)
    try:
        before = scaling._sha_snapshot(paths)
        for reference, pins in ((first, scaling.REFERENCE_HASHES), (last, PINS)):
            for name, expected in pins.items():
                if before[reference[name]] != expected:
                    raise ValueError(f"Prior experiment SHA-256 mismatch: {reference[name].name}")
        splits, _, _ = baseline._load_inputs(common, {k: before[p] for k, p in common.items()})
        frame = pd.concat(splits.values(), ignore_index=True)
        frame[NUMERIC] = ProcessFeatures().transform(frame[BASE_FEATURES])[NUMERIC]
        manifest = pd.read_csv(first["fold_manifest.csv"])
        scaling._validate_manifest(manifest, frame)
        saved = _references(last["domain_scores.csv"], manifest, frame)
        work = list(_tasks(frame, saved))
        with (threadpool_limits(limits=1), joblib.parallel_config(backend="loky", inner_max_num_threads=1)):
            results = joblib.Parallel(n_jobs=jobs, max_nbytes=None, verbose=8)(
                joblib.delayed(evaluation.evaluate_fold)(*task) for task in work)
        tables = _tables(results, last)
        rows = tables["fold_metrics"].loc[lambda x: x.scope.eq("overall") & x.budget.eq(0.05)]
        achieved = rows.groupby("model").ap.mean()
        if any(not np.isclose(achieved[k], v, rtol=0, atol=5e-5) for k, v in BASELINES.items()):
            raise ValueError("A prespecified baseline differs from EXP-011")
        choices = tables["selected_configurations"]
        selected = choices.loc[choices.stage.eq("calibration") & choices.selected]
        summary = {
            "settings": {"outer_seeds": baseline.SEEDS, "outer_folds": 15, "inner_folds": 3,
                         "candidate_budgets": cal.BUDGETS, "nu_grid": cal.NU_GRID,
                         "gamma_grid": cal.GAMMA_GRID, "fixed_parameters": cal.BASE_PARAMETERS,
                         "calibrators": cal.METHODS,
                         "selection": "Frozen G3 picks calibration internally; grid uses fixed Q2; outside comparison fixes G3 and changes one factor at a time.",
                         "controls": "70% fit pool, 15% reference, 15% common unseen diagnostic holdout, sizes 1/2, 2/3 and full with nested prefixes.",
                         "d4_weight": 0.7, "d4_complement_weight": 0.3,
                         "candidate_order": "score descending, UID ascending"},
            "baseline_ap": {k: float(achieved[k]) for k in BASELINES},
            "max_abs_reference_error": {k: float(max(part["reference_errors"][k] for part in results))
                                        for k in results[0]["reference_errors"]},
            "calibration_selection_counts": {k: int(v) for k, v in
                                             selected.calibration.value_counts().sort_index().items()},
            "grid_model_fits": len(tables["tuning_results"]),
            "input_and_reference_sha256": {p.relative_to(root).as_posix(): h for p, h in before.items()},
            "environment": {"python": platform.python_version(), "platform": platform.platform(),
                            **{name: version(name) for name in ("numpy", "pandas", "scikit-learn",
                                                                "scipy", "matplotlib", "joblib")}},
            "operational_decision": "retain_existing_configuration",
            "failures": [],
            "unverified": ["physical ground truth for normal or abnormal operation",
                           "independent field generalization", "causal separation across new plants"],
        }
        selected_rep = choices.loc[choices.seed.eq(42) & choices.fold.eq(1) & choices.stage.eq("tuning")]
        params = {r.domain: {"nu": float(r.nu), "gamma": "scale" if r.gamma == "scale" else float(r.gamma)}
                  for r in selected_rep.itertuples()}
        train_42_1 = next(task[2] for task in work if task[:2] == (42, 1))
        _publish(output, tables, summary, before, monitor, (train_42_1[NUMERIC], params))
        return summary
    finally:
        monitor.active = False


def main():
    """Run the development-only experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1, help="parallel outer folds")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    run(jobs=args.jobs)
    print(ROOT / DESTINATION)


if __name__ == "__main__":
    main()
