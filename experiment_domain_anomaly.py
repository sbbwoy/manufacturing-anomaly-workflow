"""Run observed-label diagnostics and nested process-domain anomaly experiments."""
from __future__ import annotations

import argparse
from collections import Counter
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
import experiment_domain_evaluation as evaluation
import experiment_domain_models as domain_models
import experiment_failure_diagnostics as diagnosis
import experiment_feature_scaling as scaling
import experiment_model_comparison as models
import experiment_threshold_ensemble as previous
from preprocess import BASE_FEATURES, NUMERIC, ProcessFeatures

ROOT = Path(__file__).resolve().parent
DESTINATION = Path("artifacts/experiments/exp010_011")
PRIOR_NAMES = ("summary.json", "budget_metrics.csv", "threshold_comparison.csv", "type_metrics.csv",
               "model_complementarity.csv", "rank_correlations.csv", "ensemble_screening.csv",
               "ensemble_nested_metrics.csv", "selected_weights.csv", "paired_deltas.csv",
               "candidate_stability.csv", "candidate_explanations.csv", "oof_scores.csv",
               "comparison.png", "report.md")
PREVIOUS_SCORE_SHA = "ffba0c7bb7e89c5303c945451c6f021bd37aa445dc7ea270b319847150ca1305"
G0_EXPECTED = {"ap": 0.406517, "precision_at_k": 0.3275, "recall_at_k": 0.483614}


def input_groups(root):
    """Return explicit development-only source and reference paths."""
    return (*previous._paths(root),
            {name: root / previous.DESTINATION / name for name in PRIOR_NAMES})


def feature_spec():
    """Return the prespecified engineering hypotheses and training rules."""
    description = {
        "D1": "Thermal management and rotational speed",
        "D2": "Mechanical power",
        "D3": "Tool wear",
        "D4": "Torque and torque-wear load",
        "D5": "Speed-torque relationship",
    }
    counts = Counter(feature for features in domain_models.DOMAINS.values() for feature in features)
    return {
        "domains": {d: {"features": cols, "hypothesis": description[d]}
                    for d, cols in domain_models.DOMAINS.items()},
        "direct_overlap_counts": dict(counts),
        "derived_dependence": "Temperature difference is linear in both temperatures; power uses speed and torque; torque-wear uses both load and wear.",
        "weighting": "Fixed G1-G4 use per-domain OCSVM. G2 averages domain scores equally; repeated features can receive indirect extra influence. G4 assigns half to full A5 and half to domain mean.",
        "methods": {
            "robust_z": "Maximum absolute coordinate deviation divided by 1.4826 x training MAD; zero MAD uses population SD, then exact matches to a constant score 0 and differences score 1.",
            "empirical_tail": "Maximum -log upper-tail count of absolute deviations from each training median, plus-one corrected including ties.",
            "ocsvm": "RBF, nu=0.03, gamma=0.01, training StandardScaler.",
            "isolation_forest": "200 trees, seed 42, training StandardScaler, negative decision function.",
            "mahalanobis": "Training StandardScaler, training SVD rank cutoff 1e-10 times largest singular value, robust MCD support 0.75 in retained space, seed 42, squared distance. No usable rank, < max(10, 2*rank+1) rows, or unstable MCD uses sum of squared robust coordinate scores."
        },
        "integrations": {"G0": "raw A5 OCSVM", "G1": "max domain ECDF", "G2": "mean domain ECDF",
                         "G3": "mean top two domain ECDF scores",
                         "G4": "0.5 full A5 ECDF + 0.5 mean domain ECDF"},
        "training_columns": NUMERIC,
        "label_policy": "No label, failure mode, Type, identifier or row index enters any estimator. Existing outer fold membership is reused. Inner KFold is shuffled without labels; inner failure proxy metrics govern selection.",
        "calibration": "Higher is more anomalous. Each outer ECDF uses three pooled inner OOF partitions. Inner calibration uses training-only cross-fits between the other two partitions. Midrank ECDF is fixed before held scores. G0 remains raw.",
        "candidate_policy": "Descending score, ascending UID; candidate count is ceil(budget times held rows).",
    }


def _prior_g0(path, expected, raw):
    saved = pd.read_csv(path).set_index(["seed", "fold", "UID"]).sort_index()
    if (not saved.index.equals(expected.index)
            or not saved[previous.TRACE].equals(expected[previous.TRACE])
            or not np.allclose(saved.score_ocsvm, raw.ocsvm, rtol=0, atol=1e-12)):
        raise ValueError("EXP-007 A5 score trace differs from EXP-006")
    return saved.score_ocsvm


def _tasks(frame, expected, g0):
    data = frame.set_index("UID", drop=False).rename_axis(None)
    for (seed, fold), trace in expected.groupby(level=["seed", "fold"], sort=True):
        uid = trace.index.get_level_values("UID")
        held = data.loc[uid]
        train = data.loc[~data.index.isin(uid)]
        yield int(seed), int(fold), train, held, g0.loc[(seed, fold)].rename_axis(None)


def _combine(results, diagnostic_metrics):
    tables = {}
    for name in results[0]:
        if name == "baseline_error":
            continue
        entries = [result[name] for result in results]
        tables[name] = (pd.concat(entries, ignore_index=True) if isinstance(entries[0], pd.DataFrame)
                        else pd.DataFrame.from_records(row for entry in entries for row in entry))
    tables["fold_metrics"] = pd.concat([tables["fold_metrics"].assign(experiment="EXP-011"),
                                        diagnostic_metrics.assign(experiment="EXP-010")], ignore_index=True)
    keys = ["experiment", "profile", "model", "scope", "type", "budget"]
    values = [*evaluation.METRICS, "fit_seconds", "score_seconds"]
    long = tables["fold_metrics"].melt(id_vars=keys, value_vars=values, var_name="metric")
    tables["aggregate_metrics"] = (long.groupby([*keys, "metric"], dropna=False).value
                                   .agg(mean="mean", std="std", valid_folds="count").reset_index())
    return tables


def _publish(output, tables, summary, before, monitor):
    from experiment_domain_report import render, write_plot

    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.with_name(f".{output.name}.lock")
    lock.mkdir()
    try:
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Output already exists: {output}")
        with TemporaryDirectory(prefix=".exp010-011-", dir=output.parent) as temp:
            stage = Path(temp) / "result"
            stage.mkdir()
            monitor.stage = stage
            for name, table in tables.items():
                table.to_csv(stage / f"{name}.csv", index=False)
            (stage / "domain_feature_spec.json").write_text(
                json.dumps(feature_spec(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
            write_plot(tables, stage / "comparison.png")
            if before != scaling._sha_snapshot(before):
                raise RuntimeError("A permitted data or experiment reference changed")
            expected = {path.relative_to(monitor.root).as_posix() for path in before}
            if monitor.denied or monitor.reads != expected:
                raise RuntimeError("Unexpected file-access audit results")
            summary["integrity"] = {"inputs_and_reference_unchanged": True,
                                    "protected_open_attempts": 0,
                                    "allowed_artifact_reads": sorted(monitor.reads)}
            (stage / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                                encoding="utf-8")
            (stage / "report.md").write_text(render(summary, tables), encoding="utf-8")
            previous._publish_stage(stage, output)
    finally:
        lock.rmdir()


def run(root=ROOT, jobs=1):
    """Run both experiments; refuse tampered inputs and existing outputs."""
    root = Path(root).resolve()
    output = root / DESTINATION
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}")
    common, first, second, third, fourth = input_groups(root)
    paths = [*common.values(), *first.values(), *second.values(), *third.values(), *fourth.values()]
    if any(path.resolve() != path for path in [*paths, output]):
        raise ValueError("Experiment paths cannot be redirected")
    monitor = baseline._AccessAudit(root, paths)
    sys.addaudithook(monitor)
    try:
        before = scaling._sha_snapshot(paths)
        for references, pins in ((first, scaling.REFERENCE_HASHES), (second, models.REFERENCE_HASHES),
                                 (third, previous.REFERENCE_HASHES),
                                 (fourth, {"oof_scores.csv": PREVIOUS_SCORE_SHA})):
            for name, expected in pins.items():
                if before[references[name]] != expected:
                    raise ValueError(f"Prior experiment SHA-256 mismatch: {references[name].name}")
        splits, _, _ = baseline._load_inputs(common, {name: before[path] for name, path in common.items()})
        available, flags = diagnosis.inspect_tracking(
            {name: common[f"{name}_tracking.csv"] for name in baseline.SPLITS})
        frame = pd.concat(splits.values(), ignore_index=True)
        frame[NUMERIC] = ProcessFeatures().transform(frame[BASE_FEATURES])[NUMERIC]
        manifest = pd.read_csv(first["fold_manifest.csv"])
        scaling._validate_manifest(manifest, frame)
        expected, raw = previous.align_oof(manifest, frame, pd.read_csv(third["oof_scores.csv"]))
        g0 = _prior_g0(fourth["oof_scores.csv"], expected, raw)

        # Configuration choices cannot see the EXP-010 diagnostic outputs.
        with (threadpool_limits(limits=1), joblib.parallel_config(backend="loky", inner_max_num_threads=1)):
            results = joblib.Parallel(n_jobs=jobs, max_nbytes=None, verbose=8)(
                joblib.delayed(evaluation.evaluate_fold)(*task) for task in _tasks(frame, expected, g0))
        diag_tables, diagnostic_metrics = diagnosis.diagnose(frame, manifest, raw, flags)
        tables = {**_combine(results, diagnostic_metrics), **diag_tables}
        metrics = tables["fold_metrics"]
        compare = metrics.loc[metrics.experiment.eq("EXP-011") & metrics.scope.eq("overall")
                              & metrics.budget.eq(0.05)]
        baseline_rows = compare.loc[compare.model.eq("G0")]
        actual = {name: float(baseline_rows[name].mean()) for name in G0_EXPECTED}
        if any(not np.isclose(actual[name], val, atol=0.5e-6, rtol=0) for name, val in G0_EXPECTED.items()):
            raise ValueError("G0 differs from the published A5 tuned baseline")
        chosen = tables["selected_configurations"].loc[lambda x: x.level.eq("integration") & x.selected]
        mode_columns = list(flags.columns) if flags is not None else []
        unavailable = [m for m in diagnosis.MODES if m not in mode_columns]
        omitted = ({} if mode_columns else {"failure_type_metrics.csv":
                   "No TWF/HDF/PWF/OSF/RNF fields exist in the pinned Train or Validation tracking inputs."})
        summary = {
            "settings": {"outer_seeds": baseline.SEEDS, "outer_fold_count": 15,
                         "inner_folds": 3, "inner_split": "shuffled label-free KFold, seed = 100*outer seed + fold",
                         "candidate_budgets": evaluation.BUDGETS, "reference": domain_models.BASE_PARAMETERS,
                         "method_selection": "Mean AP within 0.001; highest F2, lowest AP SD, highest AP, stable ID.",
                         "integration_gate": "Inner AP and recall must improve and precision must not worsen versus G0; otherwise G0.",
                         "stability": "Same held rows with 90% training subsample; original training ECDF held fixed."},
            "baseline_g0": actual,
            "baseline_max_abs_refit_score_difference": max(x["baseline_error"] for x in results),
            "observed_flags_by_split": available,
            "unavailable_failure_mechanisms": unavailable,
            "omitted_artifacts": omitted,
            "failure_diagnostic_scope": "Observed proxy label and disagreement flag; no reconstructed failure mechanism labels.",
            "selected_counts": {name: int(n) for name, n in chosen.configuration.value_counts().sort_index().items()},
            "domain_mcd_projection_counts": {str(k): int(v) for k, v in compare.loc[
                compare.model.str.endswith("_mahalanobis"), "covariance_rank"].value_counts().sort_index().items()},
            "domain_mcd_diagonal_fallbacks": int(compare.fit_status.eq("robust_diagonal").sum()),
            "input_and_reference_sha256": {path.relative_to(root).as_posix(): h for path, h in before.items()},
            "environment": {"python": platform.python_version(), "platform": platform.platform(),
                            **{name: version(name) for name in ("numpy", "pandas", "scikit-learn",
                                                                "scipy", "matplotlib", "joblib")}},
            "operational_decision": "retain_existing_configuration",
            "failures": [],
            "unverified": ["mechanism diagnostics without observed flags", "independent process data",
                           "causal fault explanations", "independent operating latency"],
        }
        _publish(output, tables, summary, before, monitor)
        return summary
    finally:
        monitor.active = False


def main():
    """Run on permitted developer fixtures only."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1, help="parallel outer folds")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    run(jobs=args.jobs)
    print(ROOT / DESTINATION)


if __name__ == "__main__":
    main()
