"""Reproduce the AI4I development baseline and diagnose errors on Train/Validation."""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import OneClassSVM

from compare_unsupervised import (
    SCORE_COLUMNS, SPLITS, THRESHOLD_QUANTILE, _evaluate_model, _input_paths,
    _load_features, _load_tracking_metadata, _sha256,
)
from experiment_diagnostics_report import render_report
from preprocess import BASE_FEATURES, NUMERIC, build_preprocessor
from train_models import FEATURES, TARGET, TRACK_COLS

ROOT = Path(__file__).resolve().parent
DESTINATION = Path("artifacts/experiments/exp001_002")
SVM = "one_class_svm"
MODEL = {"kernel": "rbf", "nu": 0.05, "gamma": "scale"}
SEEDS = (42, 43, 44)
FOLDS = 5
CANDIDATE_FRACTION = 0.05
FIXTURE_HASHES = {
    "preprocessor.joblib": "658fd4fd7c32d0d6e64997734d3e9b7328f44602b331cbb68e2f92d6915984f0",
    "summary.json": "cb110dcc7f730a566eada359f420490de09b9fea3849955482ac1f70770181bd",
    "validation_scores.csv": "c1c44c1221673631de9399d892c1cf86a8b7a681259e40c49408f3ff7055daa5",
}
TYPES = ("L", "M", "H")
OUTCOMES = ("TP", "FP", "FN", "TN")
METRICS = ("ap", "roc_auc", "precision_at_k", "recall_at_k", "f1", "f2",
           "fpr", "tp", "fp", "fn", "tn", "candidate_rate")


def _paths(root):
    pre = root / "artifacts/preprocessing"
    comp = root / "artifacts/unsupervised_comparison"
    return {**_input_paths(pre), "preprocessor.joblib": pre / "preprocessor.joblib",
            "summary.json": comp / "summary.json",
            "validation_scores.csv": comp / "validation_scores.csv"}


class _AccessAudit:
    """Audit Python file opens in repository data and artifact directories."""

    def __init__(self, root, allowed):
        self.root = root
        self.allowed = set(allowed)
        self.stage = None
        self.reads = set()
        self.denied = []
        self.active = True

    def __call__(self, event, args):
        if not self.active or event != "open" or isinstance(args[0], int):
            return
        path = Path(os.path.abspath(os.fsdecode(args[0])))
        if not path.is_relative_to(self.root):
            return
        relative = path.relative_to(self.root)
        if not relative.parts or relative.parts[0] not in {"data", "artifacts", "results"}:
            return
        if path.parent == self.stage:
            return
        write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
        if path in self.allowed and not args[2] & write_flags:
            self.reads.add(relative.as_posix())
            return
        self.denied.append(relative.as_posix())
        raise PermissionError(f"Unapproved experiment file access: {relative}")


def _load_inputs(paths, hashes):
    for name in FIXTURE_HASHES:
        if hashes[name] != FIXTURE_HASHES[name]:
            raise ValueError(f"SHA-256 mismatch: {name}")
    prior = json.loads(paths["summary.json"].read_text(encoding="utf-8"))
    for name, expected in prior["input_sha256"].items():
        if hashes.get(name) != expected:
            raise ValueError(f"SHA-256 mismatch: {name}")
    for name in set(paths) - set(FIXTURE_HASHES):
        if name not in prior["input_sha256"]:
            raise ValueError(f"No prior SHA-256 for {name}")

    saved_pre = joblib.load(paths["preprocessor.joblib"])
    columns = saved_pre.named_steps["columns"]
    if list(columns.get_feature_names_out()) != FEATURES:
        raise ValueError("Saved preprocessor feature schema mismatch")
    encoder = columns.named_transformers_["type"]
    scaler = columns.named_transformers_["numeric"]
    splits = {}
    for split in SPLITS:
        features = _load_features(paths[f"{split}_features.csv"], split)
        tracking = paths[f"{split}_tracking.csv"]
        meta = _load_tracking_metadata(tracking, split, len(features))
        labels = pd.read_csv(tracking, usecols=[TARGET])[TARGET]
        if len(labels) != len(meta) or not labels.isin([0, 1]).all():
            raise ValueError(f"{split}: expected one binary label per row")
        encoded = features.iloc[:, columns.output_indices_["type"]].to_numpy()
        if not np.isin(encoded, [0, 1]).all() or not (encoded.sum(axis=1) == 1).all():
            raise ValueError(f"{split}: invalid one-hot Type")
        numeric = features.iloc[:, columns.output_indices_["numeric"]].to_numpy()
        frame = meta.assign(**{TARGET: labels.astype(int)})
        frame["Type"] = encoder.inverse_transform(encoded).ravel()
        frame[NUMERIC] = scaler.inverse_transform(numeric)
        if not np.allclose(saved_pre.transform(frame[BASE_FEATURES]), features,
                           rtol=1e-9, atol=1e-9):
            raise ValueError(f"{split}: feature round-trip mismatch")
        splits[split] = frame
    audit = {}
    for key in ("UID", "source_row"):
        overlap = set(splits["train"][key]) & set(splits["validation"][key])
        audit[key] = {split: int(splits[split][key].duplicated().sum()) for split in SPLITS}
        audit[key]["intersection"] = len(overlap)
        if any(audit[key].values()):
            raise ValueError(f"Duplicate or overlapping {key}: {audit[key]}")
    return splits, prior, audit


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else np.nan


def _metrics(labels, scores, candidate):
    positives = int(labels.sum())
    negatives = len(labels) - positives
    tp = int((candidate & labels.eq(1)).sum())
    fp = int(candidate.sum()) - tp
    fn, tn = positives - tp, negatives - fp
    return {
        "rows": len(labels), "positives": positives, "candidates": tp + fp,
        "ap": average_precision_score(labels, scores) if positives else np.nan,
        "roc_auc": roc_auc_score(labels, scores) if positives and negatives else np.nan,
        "precision_at_k": _ratio(tp, tp + fp), "recall_at_k": _ratio(tp, positives),
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
        "f2": _ratio(5 * tp, 5 * tp + fp + 4 * fn),
        "fpr": _ratio(fp, negatives), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "candidate_rate": _ratio(tp + fp, len(labels)),
    }


def _saved_validation(path, validation, prior):
    saved = pd.read_csv(path)
    if (set(saved.columns) != set(TRACK_COLS) | set(SCORE_COLUMNS.values())
            or not saved[TRACK_COLS].equals(validation[TRACK_COLS])):
        raise ValueError("Saved Validation score rows do not match tracking")
    reproduced = {}
    for model, column in SCORE_COLUMNS.items():
        score = saved[column].to_numpy(dtype=float)
        if not np.isfinite(score).all():
            raise ValueError(f"Nonfinite Validation score: {model}")
        results, _ = _evaluate_model(saved[TARGET].to_numpy(), score)
        if any(not np.isclose(actual, prior["results"][model][metric], rtol=0, atol=1e-12)
               for metric, actual in results.items()):
            raise ValueError(f"Saved Validation metrics do not reproduce: {model}")
        reproduced[model] = results
    score = saved[SCORE_COLUMNS[SVM]]
    return reproduced, validation.assign(score=score, candidate=score.ge(reproduced[SVM]["threshold"]))


def _top_candidates(frame):
    k = math.ceil(len(frame) * CANDIDATE_FRACTION)
    ordered = frame.sort_values(["score", "UID"], ascending=[False, True])
    return frame.index.isin(ordered.index[:k])


def _cross_validate(frame):
    features = frame[BASE_FEATURES]
    labels = frame[TARGET]
    assignment, metrics, out_of_fold = [], [], []
    for seed in SEEDS:
        splitter = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
        for fold, (fit_rows, held_rows) in enumerate(splitter.split(features, labels), start=1):
            preprocessor = build_preprocessor()
            fit_features = preprocessor.fit_transform(features.iloc[fit_rows])
            held_features = preprocessor.transform(features.iloc[held_rows])
            model = OneClassSVM(**MODEL).fit(fit_features)
            held = frame.iloc[held_rows].assign(
                seed=seed, fold=fold, score=-model.decision_function(held_features))
            if not np.isfinite(held.score).all():
                raise ValueError(f"Nonfinite OOF scores for seed {seed}, fold {fold}")
            held["candidate"] = _top_candidates(held)
            metrics.append({"seed": seed, "fold": fold, "fit_rows": len(fit_rows),
                            **_metrics(held[TARGET], held.score, held.candidate)})
            assignment.append(held[["seed", "fold", "split", "UID", "source_row"]])
            out_of_fold.append(held)
    return pd.concat(assignment), pd.DataFrame(metrics), pd.concat(out_of_fold)


def _diagnose(validation, oof):
    types, sensitivity, errors = [], [], []
    scopes = [("validation", None, validation)]
    scopes.extend(("oof", int(seed), group) for seed, group in oof.groupby("seed"))
    for scope, seed, frame in scopes:
        key = {"scope": scope, "seed": seed}
        labels = frame[TARGET]
        mismatch = frame.label_disagreement
        # For binary labels, disagreement with the original label uniquely defines the OR label.
        alternative = labels.astype(bool).ne(mismatch).astype(int)
        for name, group in frame.groupby("Type", sort=True):
            row = _metrics(group[TARGET], group.score, group.candidate)
            types.append({**key, "type": name, "prefix_matches": int(
                group["Product ID"].str.startswith(name).sum()), **row,
                "precision": row["precision_at_k"], "recall": row["recall_at_k"]})
        for scenario, included, target in (
            ("original", frame.index, labels),
            ("exclude_disagreement", frame.index[~mismatch], labels),
            ("or_label", frame.index, alternative),
        ):
            subset = frame.loc[included]
            sensitivity.append({**key, "scenario": scenario,
                                "disagreement_rows": int(mismatch.sum()),
                                **_metrics(target.loc[included], subset.score, subset.candidate)})
        outcome = np.select([frame.candidate & labels.eq(1), frame.candidate,
                             labels.eq(1)], OUTCOMES[:3], default="TN")
        for group in OUTCOMES:
            stats = frame.loc[outcome == group, NUMERIC].describe().T
            for variable, values in stats.iterrows():
                errors.append({**key, "outcome": group, "variable": variable, **values.to_dict()})
    return pd.DataFrame(types), pd.DataFrame(sensitivity), pd.DataFrame(errors)


def run(root=ROOT):
    """Run both experiments in a repository and return the saved summary.

    The seven pinned inputs must be present. Invalid inputs raise ValueError,
    unapproved file access raises PermissionError, and an existing result
    directory raises FileExistsError. No successful result is replaced.
    """
    root = Path(root).resolve()
    output = root / DESTINATION
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}")
    paths = _paths(root)
    for path in (*paths.values(), output):
        if path.resolve() != path:
            raise ValueError(f"Experiment paths cannot be redirected: {path}")
    monitor = _AccessAudit(root, paths.values())
    sys.addaudithook(monitor)
    try:
        before = {name: _sha256(path) for name, path in paths.items()}
        splits, prior, overlap = _load_inputs(paths, before)
        validation_metrics, validation = _saved_validation(
            paths["validation_scores.csv"], splits["validation"], prior)
        frame = pd.concat(splits.values(), ignore_index=True)
        manifest, folds, oof = _cross_validate(frame)
        aggregate = folds[list(METRICS)].agg(["mean", "std", "count"]).T.rename_axis("metric")
        types, sensitivity, errors = _diagnose(validation, oof)
        oof = oof.assign(or_label=oof[TARGET].astype(bool).ne(oof.label_disagreement).astype(int),
                         prefix_matches=oof["Product ID"].str[0].eq(oof.Type))
        tables = {
            "fold_manifest": manifest,
            "fold_metrics": folds,
            "aggregate_metrics": aggregate.reset_index(),
            "oof_scores": oof[["seed", "fold", "split", "UID", "source_row", "Type", TARGET,
                               "label_disagreement", "or_label", "prefix_matches", "score", "candidate"]],
            "type_metrics": types,
            "label_sensitivity": sensitivity,
            "error_analysis": errors,
        }
        summary = {
            "input_sha256": {p.relative_to(root).as_posix(): before[n] for n, p in paths.items()},
            "identity_audit": overlap,
            "splits": {name: {"rows": len(group), "positives": int(group[TARGET].sum()),
                              "label_disagreements": int(group.label_disagreement.sum()),
                              "prefix_mismatches": int(group["Product ID"].str[0].ne(group.Type).sum())}
                       for name, group in splits.items()},
            "validation_recomputed": validation_metrics,
            "settings": {"folds": FOLDS, "seeds": SEEDS, "model": MODEL,
                         "features": FEATURES, "saved_validation_quantile": THRESHOLD_QUANTILE,
                         "fold_candidate_fraction": CANDIDATE_FRACTION,
                         "fold_candidate_rule": "ceil(n * 0.05), score descending, UID ascending",
                         "fold_manifest_rule": "fold is the held-out fold; fit uses the complement",
                         "score": "negative decision_function",
                         "stratification": TARGET, "metric_std_ddof": 1},
            "environment": {"python": platform.python_version(), "platform": platform.platform(),
                            **{package: version(package) for package in
                               ("numpy", "pandas", "scikit-learn", "scipy", "joblib")}},
            "dataset": {"name": "UCI AI4I 2020 Predictive Maintenance",
                        "doi": "10.24432/C5HS5C", "license": "CC BY 4.0",
                        "unit": "one simulated manufacturing process observation per row"},
            "failures": [],
            "unverified": ["independent field generalization", "temporal/equipment/lot leakage",
                           "physical failure causes", "production alarm criteria"],
        }

        output.parent.mkdir(parents=True, exist_ok=True)
        # Serialize concurrent publishers and refuse a previous result.
        lock = output.with_name(f".{output.name}.lock")
        lock.mkdir()
        try:
            if output.exists() or output.is_symlink():
                raise FileExistsError(f"Output already exists: {output}")
            with TemporaryDirectory(prefix=".exp001-002-", dir=output.parent) as tmp:
                stage = Path(tmp) / "result"
                stage.mkdir()
                monitor.stage = stage
                for name, table in tables.items():
                    table.to_csv(stage / f"{name}.csv", index=False)
                unchanged = before == {name: _sha256(path) for name, path in paths.items()}
                if not unchanged:
                    raise RuntimeError("Input changed during the experiment")
                expected_reads = {path.relative_to(root).as_posix() for path in paths.values()}
                if monitor.denied or monitor.reads != expected_reads:
                    raise RuntimeError("Unexpected file-access audit results")
                summary["integrity"] = {
                    "inputs_unchanged": unchanged, "protected_open_attempts": len(monitor.denied),
                    "allowed_artifact_reads": sorted(monitor.reads),
                }
                (stage / "summary.json").write_text(
                    json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
                (stage / "report.md").write_text(
                    render_report(summary, aggregate, types, sensitivity, errors), encoding="utf-8")
                stage.rename(output)
        finally:
            lock.rmdir()
        return summary
    finally:
        monitor.active = False


def main():
    """Run the fixed development experiment and print the result location."""
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
    print(ROOT / DESTINATION)


if __name__ == "__main__":
    main()
