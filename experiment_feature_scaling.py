"""Run feature ablations and scaling comparisons on the frozen EXP-001 folds."""
from __future__ import annotations

import argparse
import json
import platform
import sys
from importlib.metadata import version
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
from sklearn.svm import OneClassSVM
from sklearn.utils.validation import check_is_fitted

import experiment_baseline_diagnostics as baseline
from preprocess import BASE_FEATURES, DERIVED, NUMERIC, build_preprocessor

ROOT = Path(__file__).resolve().parent
DESTINATION = Path("artifacts/experiments/exp003_004")
TARGET = baseline.TARGET
KEYS = ["seed", "fold"]
IDENTITY = ["split", "UID", "source_row"]
METRICS = ["ap", "roc_auc", "precision_at_k", "recall_at_k", "f1", "f2", "fpr", "candidate_rate"]
TYPE_METRICS = ["ap", "recall_at_k", "fpr", "candidate_rate"]
BASELINE_TARGETS = {"ap": 0.338183, "precision_at_k": 0.271667, "recall_at_k": 0.401167}
VARIANTS = {
    "A0": ("전체 특징", (), True, StandardScaler, False),
    "A1": ("온도차 제외", (DERIVED[0],), True, StandardScaler, False),
    "A2": ("기계적 동력 제외", (DERIVED[1],), True, StandardScaler, False),
    "A3": ("토크×공구 마모시간 제외", (DERIVED[2],), True, StandardScaler, False),
    "A4": ("파생변수 3개 제외", tuple(DERIVED), True, StandardScaler, False),
    "A5": ("Type 원핫 제외", (), False, StandardScaler, False),
    "B0": ("StandardScaler", (), True, StandardScaler, False),
    "B1": ("RobustScaler", (), True, RobustScaler, False),
    "B2": ("MinMaxScaler", (), True, MinMaxScaler, False),
    "B3": ("Type별 StandardScaler", (), True, StandardScaler, True),
    "B4": ("Type별 RobustScaler", (), True, RobustScaler, True),
}
REFERENCE_HASHES = {
    "fold_manifest.csv": "348a331804cd4884161597d97b79baa5e479ec7e8e31974c5b40d7159911ea95",
    "fold_metrics.csv": "54b3eb447e188503c06dd55ded843630fd13e333de1ded0e29e3ff6efaa1e2a2",
    "oof_scores.csv": "6fe7ff167f7ec8becef706a0c2b04319cab7b5da56431dbc34f60b6d7944d719",
}
REFERENCE_NAMES = (*REFERENCE_HASHES, "aggregate_metrics.csv", "type_metrics.csv",
                   "label_sensitivity.csv", "error_analysis.csv", "summary.json", "report.md")
TOLERANCE = 1e-10


class TypeScaler(TransformerMixin, BaseEstimator):
    """Scale numeric columns separately for each Type seen during fit."""

    def __init__(self, scaler):
        self.scaler = scaler

    def fit(self, X, y=None):
        """Fit one scaler per observed Type in a nonempty Type-plus-numeric frame."""
        if X.empty or X["Type"].isna().any():
            raise ValueError("Type scaling requires nonempty training data with known Type")
        self.numeric_columns_ = X.columns.drop("Type")
        self.scalers_ = {kind: self.scaler().fit(group[self.numeric_columns_])
                         for kind, group in X.groupby("Type", sort=False, observed=True)}
        return self

    def transform(self, X):
        """Return scaled numeric values in input order or raise for unseen Type."""
        check_is_fitted(self, "scalers_")
        kinds = X["Type"]
        unknown = kinds.loc[~kinds.isin(self.scalers_)].unique()
        if len(unknown):
            raise ValueError(f"Type absent from fold training: {list(unknown)}")
        result = np.empty((len(X), len(self.numeric_columns_)))
        for kind, scaler in self.scalers_.items():
            positions = np.flatnonzero(kinds.eq(kind).to_numpy())
            if positions.size:
                result[positions] = scaler.transform(X.iloc[positions][self.numeric_columns_])
        return result

    def get_feature_names_out(self, input_features=None):
        """Return numeric output column names after fit."""
        check_is_fitted(self, "scalers_")
        return self.numeric_columns_.to_numpy(dtype=object)


def _preprocessor(variant):
    _, omitted, with_type, scaler, by_type = VARIANTS[variant]
    prep = build_preprocessor()
    columns = prep.named_steps["columns"]
    encoded_type = columns.transformers[0]
    numeric_columns = [name for name in NUMERIC if name not in omitted]
    numeric = ("numeric", TypeScaler(scaler) if by_type else scaler(),
               ["Type", *numeric_columns] if by_type else numeric_columns)
    columns.set_params(transformers=[encoded_type, numeric] if with_type else [numeric])
    return prep


def _validate_manifest(manifest, frame):
    if list(manifest.columns) != [*KEYS, *IDENTITY] or manifest.isna().any().any():
        raise ValueError("Unexpected EXP-001 manifest schema or missing values")
    if set(manifest.seed) != set(baseline.SEEDS) or manifest.duplicated(["seed", "UID"]).any():
        raise ValueError("EXP-001 manifest seeds or UID assignments are invalid")
    expected = frame[IDENTITY].sort_values("UID").reset_index(drop=True)
    for seed, rows in manifest.groupby("seed"):
        actual = rows[IDENTITY].sort_values("UID").reset_index(drop=True)
        if not actual.equals(expected) or set(rows.fold) != set(range(1, baseline.FOLDS + 1)):
            raise ValueError(f"EXP-001 manifest does not match development rows for seed {seed}")


def _fit_fold(variant, train, held):
    prep = _preprocessor(variant)
    fitted = prep.fit_transform(train[BASE_FEATURES])
    evaluated = prep.transform(held[BASE_FEATURES])
    model = OneClassSVM(**baseline.MODEL).fit(fitted)
    scores = -model.decision_function(evaluated)
    if not np.isfinite(scores).all():
        raise ValueError(f"Nonfinite scores for {variant}")
    features = prep.named_steps["columns"].get_feature_names_out()
    corr = pd.DataFrame(fitted, columns=features).corr(method="pearson")
    pairs = [(i, j, corr.at[i, j]) for i, j in combinations(features, 2)]
    return scores, float(model._gamma), len(features), pairs


def _evaluate(manifest, frame):
    data = frame.set_index("UID", drop=False).rename_axis(None)
    results, scores, correlations = [], [], []
    trace = [*KEYS, *IDENTITY, "Type", TARGET, "score", "candidate"]
    for (seed, fold), assignment in manifest.groupby(KEYS, sort=True):
        held = data.loc[assignment.UID]
        train = data.loc[~data.index.isin(assignment.UID)]
        for variant in VARIANTS:
            anomaly, gamma, width, pairs = _fit_fold(variant, train, held)
            group = held.assign(variant=variant, seed=seed, fold=fold, score=anomaly)
            group["candidate"] = baseline._top_candidates(group)
            key = {"variant": variant, "seed": int(seed), "fold": int(fold)}
            results.append({**key, "fit_rows": len(train), "n_features": width, "gamma": gamma,
                            **baseline._metrics(group[TARGET], group.score, group.candidate)})
            scores.append(group[["variant", *trace]])
            correlations.extend({**key, "fit_rows": len(train), "feature_a": left,
                                 "feature_b": right, "pearson_r": value}
                                for left, right, value in pairs)
    return pd.DataFrame(results), pd.concat(scores, ignore_index=True), pd.DataFrame(correlations)


def _verify_baselines(folds, scores, prior_folds, prior_scores):
    fit_metrics = ["fit_rows", "rows", "positives", "candidates", *METRICS, "tp", "fp", "fn", "tn"]
    score_keys = [*KEYS, "UID"]
    trace = ["split", "source_row", "Type", TARGET, "candidate"]
    expected_metrics = prior_folds.set_index(KEYS).sort_index()[fit_metrics]
    expected_scores = prior_scores.set_index(score_keys).sort_index()
    max_diff = {}
    for variant in ("A0", "B0"):
        actual_metrics = folds.loc[folds.variant.eq(variant)].set_index(KEYS).sort_index()[fit_metrics]
        actual_scores = scores.loc[scores.variant.eq(variant)].set_index(score_keys).sort_index()
        if (not actual_metrics.index.equals(expected_metrics.index)
                or not actual_scores.index.equals(expected_scores.index)
                or not actual_scores[trace].equals(expected_scores[trace])
                or not np.allclose(actual_metrics, expected_metrics, rtol=0, atol=TOLERANCE)
                or not np.allclose(actual_scores.score, expected_scores.score, rtol=0, atol=TOLERANCE)):
            raise ValueError(f"{variant} does not reproduce saved EXP-001 fold results")
        for metric, expected in BASELINE_TARGETS.items():
            if not np.isclose(actual_metrics[metric].mean(), expected, rtol=0, atol=0.5e-6):
                raise ValueError(f"{variant} differs from stated baseline {metric}")
        max_diff[variant] = float((actual_scores.score - expected_scores.score).abs().max())
    return max_diff


def _paired(folds):
    rows = []
    for variant, group in folds.groupby("variant", sort=True):
        ref = variant[0] + "0"
        compare = group.merge(folds.loc[folds.variant.eq(ref), [*KEYS, *METRICS]],
                              on=KEYS, validate="one_to_one", suffixes=("", "_baseline"))
        for row in compare.to_dict("records"):
            for metric in METRICS:
                rows.append({"variant": variant, "baseline": ref, **{k: row[k] for k in KEYS},
                             "metric": metric, "value": row[metric],
                             "baseline_value": row[metric + "_baseline"],
                             "delta": row[metric] - row[metric + "_baseline"]})
    return pd.DataFrame(rows)


def _aggregate(paired, folds):
    seed_deltas = paired.groupby(["variant", "metric", "seed"]).delta.mean().unstack("seed")
    rows = []
    for (variant, metric), group in paired.groupby(["variant", "metric"], sort=False):
        by_seed = seed_deltas.loc[variant, metric]
        direction = -1 if metric == "fpr" else 1
        rows.append({"variant": variant, "metric": metric, "folds": len(group),
                     "mean": group.value.mean(), "std": group.value.std(),
                     "paired_delta_mean": group.delta.mean(), "paired_delta_std": group.delta.std(),
                     **{f"seed_{seed}_delta": by_seed[seed] for seed in baseline.SEEDS},
                     "seeds_improved": (int((direction * by_seed > TOLERANCE).sum())
                                        if metric != "candidate_rate" else None)})
    for variant, group in folds.groupby("variant", sort=True):
        rows.append({"variant": variant, "metric": "gamma", "folds": len(group),
                     "mean": group.gamma.mean(), "std": group.gamma.std()})
    return pd.DataFrame(rows)


def _type_summary(scores):
    rows = []
    for (variant, seed, kind), group in scores.groupby(["variant", "seed", "Type"], sort=True):
        metrics = baseline._metrics(group[TARGET], group.score, group.candidate)
        rows.append({"variant": variant, "baseline": variant[0] + "0", "seed": seed, "type": kind,
                     **{name: metrics[name] for name in ["rows", "positives", *TYPE_METRICS]}})
    table = pd.DataFrame(rows)
    refs = table.loc[table.variant.eq(table.baseline), ["baseline", "seed", "type", *TYPE_METRICS]]
    out = table.merge(refs, on=["baseline", "seed", "type"], validate="many_to_one",
                      suffixes=("", "_baseline"))
    for metric in TYPE_METRICS:
        out[metric + "_delta"] = out[metric] - out[metric + "_baseline"]
    return out.rename(columns={col: col.replace("recall_at_k", "recall")
                               for col in out if col.startswith("recall_at_k")})


def _screen(aggregate):
    rows = {}
    for variant in VARIANTS:
        if variant.endswith("0"):
            continue
        relevant = aggregate.loc[aggregate.variant.eq(variant)].set_index("metric").loc[
            list(BASELINE_TARGETS)]

        def meets(column):
            return bool(relevant.at["ap", column] > TOLERANCE
                        and relevant.at["recall_at_k", column] > TOLERANCE
                        and relevant.at["precision_at_k", column] >= -TOLERANCE)

        rows[variant] = {
            "meets_mean_criteria": meets("paired_delta_mean"),
            "seeds_meeting_criteria": [seed for seed in baseline.SEEDS if meets(f"seed_{seed}_delta")],
        }
    return rows


def _inputs(root):
    sources = baseline._paths(root)
    reference = {name: root / baseline.DESTINATION / name for name in REFERENCE_NAMES}
    return sources, reference


def _sha_snapshot(paths):
    return {path: baseline._sha256(path) for path in paths}


def _publish(output, tables, summary, before, monitor):
    from experiment_feature_scaling_report import render, write_plot

    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.with_name(f".{output.name}.lock")
    lock.mkdir()
    try:
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Output already exists: {output}")
        with TemporaryDirectory(prefix=".exp003-004-", dir=output.parent) as temp:
            stage = Path(temp) / "result"
            stage.mkdir()
            monitor.stage = stage
            for name, table in tables.items():
                table.to_csv(stage / f"{name}.csv", index=False)
            write_plot(tables["aggregate_metrics"], stage / "comparison.png")
            if before != _sha_snapshot(before):
                raise RuntimeError("An input or EXP-001 artifact changed")
            expected = {path.relative_to(monitor.root).as_posix() for path in before}
            if monitor.denied or monitor.reads != expected:
                raise RuntimeError("Unexpected file-access audit results")
            summary["integrity"] = {"inputs_and_reference_unchanged": True,
                                    "protected_open_attempts": 0,
                                    "allowed_artifact_reads": sorted(monitor.reads)}
            (stage / "summary.json").write_text(
                json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            (stage / "report.md").write_text(render(summary, tables), encoding="utf-8")
            stage.rename(output)
    finally:
        lock.rmdir()


def run(root=ROOT):
    """Run and publish the fixed experiments. Reject inconsistent inputs and existing output."""
    root = Path(root).resolve()
    output = root / DESTINATION
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}")
    sources, reference = _inputs(root)
    paths = [*sources.values(), *reference.values()]
    if any(path.resolve() != path for path in [*paths, output]):
        raise ValueError("Experiment paths cannot be redirected")
    monitor = baseline._AccessAudit(root, paths)
    sys.addaudithook(monitor)
    try:
        before = _sha_snapshot(paths)
        for name, expected in REFERENCE_HASHES.items():
            if before[reference[name]] != expected:
                raise ValueError(f"EXP-001 SHA-256 mismatch: {name}")
        splits, _, _ = baseline._load_inputs(sources, {n: before[p] for n, p in sources.items()})
        frame = pd.concat(splits.values(), ignore_index=True)
        manifest = pd.read_csv(reference["fold_manifest.csv"])
        _validate_manifest(manifest, frame)
        folds, scores, correlations = _evaluate(manifest, frame)
        matches = _verify_baselines(folds, scores, pd.read_csv(reference["fold_metrics.csv"]),
                                    pd.read_csv(reference["oof_scores.csv"]))
        paired = _paired(folds)
        aggregate = _aggregate(paired, folds)
        tables = {"fold_metrics": folds, "aggregate_metrics": aggregate, "paired_deltas": paired,
                  "type_metrics": _type_summary(scores), "feature_correlations": correlations,
                  "oof_scores": scores}
        summary = {
            "settings": {"fold_manifest": reference["fold_manifest.csv"].relative_to(root).as_posix(),
                         "seeds": baseline.SEEDS, "folds_per_seed": baseline.FOLDS,
                         "model": baseline.MODEL, "candidate_fraction": baseline.CANDIDATE_FRACTION,
                         "candidate_order": "score descending, UID ascending",
                         "correlation": "Pearson on transformed model features in the fit partition",
                         "baseline_tolerance": TOLERANCE,
                         "number_of_fits": len(folds), "oof_rows": len(scores)},
            "variants": {name: {"description": spec[0], "omitted_numeric": spec[1],
                                "include_type_one_hot": spec[2], "scaler": spec[3].__name__,
                                "scale_by_type": spec[4]} for name, spec in VARIANTS.items()},
            "input_and_reference_sha256": {p.relative_to(root).as_posix(): h for p, h in before.items()},
            "baseline_max_abs_oof_score_difference": matches,
            "baseline_reference_metrics": BASELINE_TARGETS,
            "adoption_screen": _screen(aggregate),
            "operational_decision": "retain_existing_configuration",
            "environment": {"python": platform.python_version(), "platform": platform.platform(),
                            **{name: version(name) for name in
                               ("numpy", "pandas", "scikit-learn", "scipy", "matplotlib", "joblib")}},
            "failures": [],
            "unverified": ["independent field generalization", "physical causes",
                           "isolating the effect of feature/scaling changes from effective gamma"],
        }
        _publish(output, tables, summary, before, monitor)
        return summary
    finally:
        monitor.active = False


def main():
    """Run the experiment on the repository's pinned development inputs."""
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
    print(ROOT / DESTINATION)


if __name__ == "__main__":
    main()
