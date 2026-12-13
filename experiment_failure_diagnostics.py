"""Post-hoc failure-proxy and optional observed mechanism diagnostics."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

import experiment_baseline_diagnostics as baseline
import experiment_threshold_ensemble_core as ranking

MODES = ("TWF", "HDF", "PWF", "OSF", "RNF")
DIAGNOSTIC_MODELS = ("a5_default", "iforest", "lof", "pca", "ae01", "ocsvm")
TARGET = baseline.TARGET


def inspect_tracking(paths):
    """Return observed mode fields by split without reading any other CSV."""
    available = {}
    for name, path in paths.items():
        header = pd.read_csv(path, nrows=0)
        available[name] = [mode for mode in MODES if mode in header.columns]
    common = [mode for mode in MODES if all(mode in cols for cols in available.values())]
    if not common:
        return available, None
    parts = [pd.read_csv(path, usecols=["UID", *common]) for path in paths.values()]
    flags = pd.concat(parts, ignore_index=True).set_index("UID", verify_integrity=True)
    if not flags.isin([0, 1]).all().all():
        raise ValueError("Observed mechanism flags must be binary")
    return available, flags


def mechanism_metrics(labels, score, candidate):
    """Use the entire evaluation fold, including other mechanisms as negatives."""
    positive = int(labels.sum())
    detected = int(np.count_nonzero(labels.to_numpy(dtype=bool) & candidate))
    return {"rows": len(labels), "positives": positive, "detected": detected,
            "missed": positive - detected, "recall": detected / positive if positive else np.nan,
            "ap": average_precision_score(labels, score) if positive else np.nan,
            "valid_fold": int(positive > 0)}


def diagnose(frame, manifest, scores, observed_flags=None):
    """Describe known labels only. Unobserved mechanism targets never enter the tables."""
    facts = frame[["UID", "split", "Type", TARGET, "label_disagreement"]].copy()
    if observed_flags is not None:
        if set(observed_flags.index) != set(facts.UID):
            raise ValueError("Observed mechanism UID population differs")
        facts = facts.join(observed_flags, on="UID")
        if set(observed_flags.columns) == set(MODES):
            facts["multiple_observed_flags"] = facts[list(MODES)].sum(axis=1).gt(1)
    distribution = []
    for split, part in [("all", facts), *facts.groupby("split", sort=True)]:
        for kind, subset in part.groupby("Type", sort=True):
            row = {"split": split, "type": kind, "observations": len(subset),
                   "machine_failure_proxy_positive": int(subset[TARGET].sum()),
                   "recorded_label_disagreement": int(subset.label_disagreement.sum())}
            if observed_flags is not None:
                row.update({m: int(subset[m].sum()) for m in observed_flags})
            if "multiple_observed_flags" in subset:
                row["multiple_observed_flags"] = int(subset.multiple_observed_flags.sum())
            distribution.append(row)

    ordered = facts.set_index("UID", drop=False)
    fold_metrics, details, mode_rows = [], [], []
    for (seed, fold), _ in manifest.groupby(["seed", "fold"], sort=True):
        raw = scores.loc[(seed, fold)]
        labels = ordered.loc[raw.index]
        target = labels[TARGET]
        for name in DIAGNOSTIC_MODELS:
            score = raw[name].to_numpy()
            mask = ranking.top_mask(labels.UID, score, 0.05)
            base = {"seed": seed, "fold": fold, "model": name}
            fold_metrics.append({**base, "integration": "", "profile": "saved_oof_proxy",
                                 "scope": "overall", "type": "", "budget": 0.05,
                                 **baseline._metrics(target, score, mask)})
            y = target.to_numpy(dtype=bool)
            outcome = np.select([mask & y, mask & ~y, ~mask & y], ["TP", "FP", "FN"], default="TN")
            view = labels.assign(score=score, outcome=outcome, candidate=mask)
            for (group, mismatch), items in view.groupby(["outcome", "label_disagreement"], sort=True):
                details.append({**base, "target": "machine_failure_proxy", "outcome": group,
                                "label_disagreement": bool(mismatch), "rows": len(items),
                                "score_mean": items.score.mean(), "score_sd": items.score.std(),
                                "score_p25": items.score.quantile(.25), "score_median": items.score.median(),
                                "score_p75": items.score.quantile(.75)})
            if observed_flags is not None:
                for mode in observed_flags:
                    flag = labels[mode]
                    mode_rows.append({**base, "mechanism": mode,
                                      **mechanism_metrics(flag, score, mask)})
                    for outcome_name, index in (("detected", flag.eq(1) & mask),
                                                ("missed", flag.eq(1) & ~mask)):
                        values = view.loc[index, "score"]
                        details.append({**base, "target": mode, "outcome": outcome_name,
                                        "rows": len(values), "score_mean": values.mean(),
                                        "score_sd": values.std(), "score_p25": values.quantile(.25),
                                        "score_median": values.median(), "score_p75": values.quantile(.75)})
    tables = {"failure_type_distribution": pd.DataFrame(distribution),
              "failure_type_error_analysis": pd.DataFrame(details)}
    if mode_rows:
        by_fold = pd.DataFrame(mode_rows)
        aggregates = by_fold.groupby(["model", "mechanism"], as_index=False).agg(
            rows=("rows", "sum"), positives=("positives", "sum"), detected=("detected", "sum"),
            missed=("missed", "sum"), recall=("recall", "mean"), ap=("ap", "mean"),
            valid_fold=("valid_fold", "sum"))
        tables["failure_type_metrics"] = pd.concat(
            [by_fold.assign(scope="fold"), aggregates.assign(scope="15_fold_mean")], ignore_index=True)
    return tables, pd.DataFrame(fold_metrics)
