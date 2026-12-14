"""EXP-013 development-only conditional residual anomaly detection."""
from __future__ import annotations

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
import re
import sys
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import experiment_baseline_diagnostics as baseline
import experiment_calibration_models as cal
import experiment_feature_scaling as scaling
import experiment_residual_evaluation as evaluation
import experiment_score_calibration as previous
import experiment_threshold_ensemble as publishing
from preprocess import BASE_FEATURES, NUMERIC, ProcessFeatures

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = Path("artifacts/experiments")
DESTINATION = EXPERIMENTS / "exp013"
PREVIOUS_ARTIFACTS = (
    "summary.json", "score_distribution.csv", "score_scale_diagnostics.csv", "feature_density_diagnostics.csv",
    "boundary_diagnostics.csv", "calibration_metrics.csv", "tuning_results.csv", "selected_configurations.csv",
    "fold_metrics.csv", "aggregate_metrics.csv", "paired_deltas.csv", "candidate_stability.csv", "oof_scores.csv",
    "score_distribution.png", "decision_boundaries.png", "calibration_comparison.png", "report.md",
)
PINS = {"oof_scores.csv": "f68bc5f2573561ad138f1fae0f4bf587ca597911e944f412350484fe36d31857",
        "candidate_stability.csv": "b36522b7fb578abe6e8f69bb58e377f1c72f5b1ae97668a81f5f9b2578d9ae1a"}
KEYS = ["seed", "fold", "UID"]


def input_groups(root):
    """Return only allowed development fixtures and earlier experiment files."""
    return (*previous.input_groups(root),
            {name: root / previous.DESTINATION / name for name in PREVIOUS_ARTIFACTS})


def read_references(path, manifest, frame):
    """Check whole OOF trace and 5% candidate flags for the five saved references."""
    saved = pd.read_csv(path).set_index(KEYS).sort_index()
    expected = (manifest.merge(frame[["UID", "Type", baseline.TARGET]], on="UID", validate="many_to_one")
                .set_index(KEYS).sort_index())
    trace = ["split", "source_row", "Type", baseline.TARGET]
    if not saved.index.is_unique or not saved.index.equals(expected.index) or not saved[trace].equals(expected[trace]):
        raise ValueError("EXP-012 scores and development fold trace do not match")
    for _, part in saved.groupby(level=["seed", "fold"], sort=True):
        for name in evaluation.REFERENCES.values():
            if not np.array_equal(cal.mask(part.index.get_level_values("UID"), part[name]), part[f"candidate_{name}"]):
                raise ValueError(f"EXP-012 candidate order differs for {name}")
    return saved


def _run_fold(root, args):
    # Workers receive in-memory development slices; they never need project data files.
    monitor = baseline._AccessAudit(root, ())
    sys.addaudithook(monitor)
    try:
        result = evaluation.evaluate_fold(*args)
        if monitor.denied or monitor.reads:
            raise RuntimeError("Unexpected worker file-access audit results")
        return result
    finally:
        monitor.active = False


def _tables(results, earlier):
    tables = {}
    for name, first in results[0].items():
        parts = [result[name] for result in results]
        tables[name] = (pd.concat(parts, ignore_index=True) if isinstance(first, pd.DataFrame)
                        else pd.DataFrame.from_records(row for part in parts for row in part))
    earlier = pd.read_csv(earlier)
    earlier = earlier.loc[earlier.model.isin(evaluation.REFERENCES.values())
                          & earlier.scheme.isin(["outer_90pct_shared", "exp011_outer_90pct"])]
    earlier = earlier.assign(model=earlier.model.map({v: k for k, v in evaluation.REFERENCES.items()}),
                             scheme="reused_" + earlier.scheme)
    tables["candidate_stability"] = pd.concat([tables["candidate_stability"], earlier], ignore_index=True)
    measures = [*evaluation.METRIC_NAMES, "fit_seconds", "score_seconds", "selection_seconds"]
    ids = ["model", "budget"]
    long = tables["fold_metrics"].melt(id_vars=ids, value_vars=measures, var_name="metric")
    tables["aggregate_metrics"] = (long.groupby([*ids, "metric"]).value
                                   .agg(mean="mean", std="std", valid_folds="count").reset_index())
    return tables


def _validate(tables):
    fold = tables["fold_metrics"]
    means = fold.loc[fold.budget.eq(0.05)].groupby("model").mean(numeric_only=True)
    if not all(fold.loc[fold.model.eq("NESTED")].groupby("budget").size().eq(15)):
        raise ValueError("Expected 15 outer folds")
    for name, expected in evaluation.EXPECTED.items():
        columns = ["ap", "precision_at_k", "recall_at_k"][:len(expected)]
        if not np.allclose(means.loc[name, columns].to_numpy(dtype=float), expected, rtol=0, atol=5e-5):
            raise ValueError(f"Saved reference differs from published metrics: {name}: {means.loc[name, columns]}")
    return means


def _publish(output, tables, summary, before, monitor):
    from experiment_residual_report import render, write_plots

    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.with_name(f".{output.name}.lock")
    lock.mkdir()
    try:
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Output already exists: {output}")
        with TemporaryDirectory(prefix=".exp013-", dir=output.parent) as temp:
            stage = Path(temp) / "result"
            stage.mkdir()
            monitor.stage = stage
            write_plots(tables, stage)
            for name, table in tables.items():
                table.to_csv(stage / (name + ".csv"), index=False)
            if before != scaling._sha_snapshot(before):
                raise RuntimeError("An allowed input or earlier experiment artifact changed")
            expect = {path.relative_to(monitor.root).as_posix() for path in before}
            if monitor.denied or monitor.reads != expect:
                raise RuntimeError("Unexpected file-access audit results")
            summary["integrity"] = {"inputs_and_reference_unchanged": True, "protected_open_attempts": 0,
                                    "allowed_artifact_reads": sorted(monitor.reads)}
            (stage / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                                encoding="utf-8")
            (stage / "report.md").write_text(render(summary, tables), encoding="utf-8")
            publishing._publish_stage(stage, output)
    finally:
        lock.rmdir()


def run(root=ROOT, jobs=1, output_name=DESTINATION.name):
    """Run EXP-013 against verified development inputs. Refuse to overwrite outputs."""
    if jobs < 1 or not re.fullmatch(r"exp013(?:_[a-z0-9]+)?", output_name):
        raise ValueError("Expected jobs >= 1 and output name exp013 or exp013_<suffix>")
    root = Path(root).resolve()
    output = root / EXPERIMENTS / output_name
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}")
    groups = input_groups(root)
    common, first = groups[:2]
    last = groups[-1]
    paths = [p for group in groups for p in group.values()]
    if any(path.resolve() != path for path in [*paths, output]):
        raise ValueError("Experiment paths cannot be redirected")

    monitor = baseline._AccessAudit(root, paths)
    sys.addaudithook(monitor)
    try:
        before = scaling._sha_snapshot(paths)
        for reference, pins in ((first, scaling.REFERENCE_HASHES), (last, PINS)):
            for name, digest in pins.items():
                if before[reference[name]] != digest:
                    raise ValueError(f"Prior experiment SHA-256 mismatch: {name}")
        splits, _, _ = baseline._load_inputs(common, {name: before[path] for name, path in common.items()})
        frame = pd.concat(splits.values(), ignore_index=True)
        frame[NUMERIC] = ProcessFeatures().transform(frame[BASE_FEATURES])[NUMERIC]
        manifest = pd.read_csv(first["fold_manifest.csv"])
        scaling._validate_manifest(manifest, frame)
        saved = read_references(last["oof_scores.csv"], manifest, frame)
        with (threadpool_limits(limits=1), joblib.parallel_config(backend="loky", inner_max_num_threads=1)):
            results = joblib.Parallel(n_jobs=jobs, max_nbytes=None, verbose=8)(
                joblib.delayed(_run_fold)(root, task) for task in previous._tasks(frame, saved))
        tables = _tables(results, last["candidate_stability.csv"])
        means = _validate(tables)
        chosen = tables["selected_configurations"]
        selected = chosen.loc[chosen.stage.eq("outer_fit")]
        summary = {
            "settings": {"outer_seeds": baseline.SEEDS, "outer_folds": 15, "inner_folds": 3,
                         "candidate_budgets": cal.BUDGETS, "weights": evaluation.WEIGHTS,
                         "candidate_order": "score descending, UID ascending",
                         "calibration": "Disjoint 80:20 fit:calibration within each training fold, same fitted model",
                         "selection": "Inner validation failure proxies only; mean AP, Recall, Precision, AP SD, ID",
                         "fit_target": "process features only (process variable for regressions); no failure labels"},
            "baseline_ap": {key: float(means.loc[key, "ap"]) for key in evaluation.REFERENCES},
            "nested": {key: float(means.loc["NESTED", key]) for key in evaluation.METRIC_NAMES},
            "selection_counts": {str(k): int(v) for k, v in selected.configuration.value_counts().items()},
            "input_and_reference_sha256": {path.relative_to(root).as_posix(): digest for path, digest in before.items()},
            "environment": {"python": platform.python_version(), "platform": platform.platform(),
                            **{n: version(n) for n in ("numpy", "pandas", "scikit-learn", "scipy", "matplotlib", "joblib")}},
            "operational_decision": "retain_existing_configuration",
            "failures": [],
            "unverified": ["independent field performance", "causal failure mechanisms", "physical anomaly ground truth"],
        }
        _publish(output, tables, summary, before, monitor)
        return summary
    finally:
        monitor.active = False


def main():
    """Run the EXP-013 CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--output-name", default=DESTINATION.name)
    args = parser.parse_args()
    run(jobs=args.jobs, output_name=args.output_name)
    print(ROOT / EXPERIMENTS / args.output_name)


if __name__ == "__main__":
    main()