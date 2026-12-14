"""Nested selection and fold diagnostics for EXP-013."""
from itertools import combinations, product
from time import perf_counter

import numpy as np
import pandas as pd

import experiment_baseline_diagnostics as baseline
import experiment_calibration_evaluation as prior
import experiment_calibration_models as cal
from experiment_calibration_nested import metrics, partitions
from experiment_model_comparison import _stability_table
from experiment_residual_models import (ABLATIONS, DIRECTION_FEATURES, bank)
from preprocess import NUMERIC

TARGET = baseline.TARGET
REFERENCES = {"B0": prior.A5, "B1": prior.OLD, "B2": prior.COMBINED, "B3": prior.D4, "B4": prior.CENTER}
EXPECTED = {"B0": (0.4065, 0.3275, 0.4836), "B1": (0.4608,), "B2": (0.4970,),
            "B3": (0.5437,), "B4": (0.5409, 0.3992, 0.5892)}
WEIGHTS = (0.5, 0.7, 0.9, 1.0)
COMPLEMENTS = ("D1", "D2", "D5", "residual", "conditional")
TYPES = ("C0", "C1", "C2", "C3", "C4")
STABILITY = ("NESTED", "A0", "residual_selected", "conditional_selected")
METRIC_NAMES = prior.prior.METRICS


def _mean_inner(held, scores):
    measures = [metrics(frame, np.asarray(score)) for frame, score in zip(held, scores, strict=True)]
    ap = np.array([m["ap"] for m in measures])
    return {"inner_ap": ap.mean(), "inner_recall": np.mean([m["recall_at_k"] for m in measures]),
            "inner_precision": np.mean([m["precision_at_k"] for m in measures]), "inner_ap_std": ap.std(ddof=1)}


def _winner(rows):
    return min(rows, key=lambda r: (-r["inner_ap"], -r["inner_recall"], -r["inner_precision"],
                                    r["inner_ap_std"], r["configuration"]))


def _integration(scores, complement, weight, residual, conditional):
    if weight == 1:
        return scores["D4"]
    name = {"residual": residual, "conditional": conditional}.get(complement, complement)
    return weight * scores["D4"] + (1 - weight) * scores[name]


def select(train, seed, key):
    """Choose residual, Type and restricted D4 integrations using only inner-validation metrics."""
    held, scores, rows = [], [], []
    started = perf_counter()
    for i, (fit, valid) in enumerate(partitions(train, seed)):
        held.append(train.iloc[valid])
        score, _, _, _, _, split = bank(train.iloc[fit], held[-1], seed * 10 + i, basic=False)
        scores.append(score)
        rows.append({**key, "stage": "inner_partition", "inner_fold": i + 1, **split})
    choices = {}
    for group, names in (("residual", [name for name in scores[0] if name.startswith("R")]),
                         ("conditional", TYPES)):
        results = [{**key, "stage": group, "configuration": name,
                    **_mean_inner(held, [point[name] for point in scores])} for name in names]
        choice = _winner(results)
        choices[group] = choice["configuration"]
        rows.extend({**row, "selected": row is choice} for row in results)
    combinations_ = [("none", 1.0), *product(COMPLEMENTS, WEIGHTS[:-1])]
    integrations = [
        {**key, "stage": "integration", "configuration": f"{name}:{weight}", "complement": name,
         "weight": weight, **_mean_inner(held, [_integration(s, name, weight, **choices) for s in scores])}
        for name, weight in combinations_
    ]
    chosen = _winner(integrations)
    rows.extend({**row, "selected": row is chosen} for row in integrations)
    return choices, chosen, rows, perf_counter() - started


def _candidate_allocations(frame, scores, budget):
    # Separate policy: fixed global count apportioned by Type via largest remainders.
    groups = frame.groupby("Type", sort=True, dropna=False).indices
    total = cal.mask(frame.UID, scores, budget).sum()
    expected = {kind: len(idx) * total / len(frame) for kind, idx in groups.items()}
    counts = {kind: int(n) for kind, n in expected.items()}
    remaining = total - sum(counts.values())
    for kind in sorted(counts, key=lambda value: (counts[value] - expected[value], str(value)))[:remaining]:
        counts[kind] += 1
    result = np.zeros(len(frame), dtype=bool)
    for kind, idx in groups.items():
        order = np.lexsort((frame.UID.to_numpy()[idx], -scores[idx]))
        result[idx[order[:counts[kind]]]] = True
    return result


def _conditional_rows(held, scores, status, budget, key):
    for name in (*TYPES, *ABLATIONS, "residual_selected", "conditional_selected", "NESTED", *REFERENCES):
        for policy in (("global", "type_quota") if name == "C1" else ("global",)):
            mask = (cal.mask(held.UID, scores[name], budget) if policy == "global" else
                    _candidate_allocations(held, scores[name], budget))
            groups = {"overall": np.arange(len(held)), **held.groupby("Type", sort=True).indices}
            for kind, idx in groups.items():
                yield {**key, "model": name, "budget": budget, "Type": kind, "policy": policy,
                       "fallback_rows": int(np.sum(status[idx] != "type_specific")) if name in TYPES[1:] else np.nan,
                       **baseline._metrics(held.iloc[idx][TARGET], scores[name][idx], mask[idx])}


def _complements(held, scores, key):
    groups = list(combinations(ABLATIONS, 2))
    groups += [("D4", name) for name in (*COMPLEMENTS[:3], "residual_selected", "conditional_selected")]
    groups += [("B4", "NESTED"), ("B3", "NESTED"), ("B2", "NESTED")]
    y = held[TARGET].to_numpy(dtype=bool)
    masks = {name: cal.mask(held.UID, scores[name]) for pair in groups for name in pair}
    for a, b in groups:
        ma, mb = masks[a], masks[b]
        union = ma | mb
        common = ma & mb
        yield {**key, "left": a, "right": b, "spearman": cal.rank_correlation(scores[a], scores[b]),
               "jaccard": common.sum() / union.sum(), "intersection": common.sum(),
               "only_left": (ma & ~mb).sum(), "only_right": (mb & ~ma).sum(),
               "common_positive": (common & y).sum(), "only_left_positive": (ma & ~mb & y).sum(),
               "only_right_positive": (mb & ~ma & y).sum(), "union": union.sum(),
               "union_positive": (union & y).sum()}


def _evaluate(train, held, key, scores, costs, status):
    fold_metrics, deltas, conditionals = [], [], []
    for budget in cal.BUDGETS:
        rows = {name: metrics(held, score, budget) for name, score in scores.items()}
        for name, measured in rows.items():
            fold_metrics.append({**key, "model": name, "budget": budget, **measured, **costs.get(name, {})})
            if name in {*REFERENCES, *STABILITY, *ABLATIONS, *TYPES, "D4"}:
                for ref in REFERENCES:
                    deltas.extend({**key, "model": name, "reference": ref, "budget": budget, "metric": metric,
                                   "value": measured[metric], "reference_value": rows[ref][metric],
                                   "delta": measured[metric] - rows[ref][metric]} for metric in METRIC_NAMES)
        conditionals.extend(_conditional_rows(held, scores, status, budget, key))

    ablation, directions = [], []
    for row in fold_metrics:
        name = row["model"]
        if name in ABLATIONS:
            features = ABLATIONS[name]
            corr = train[list(features)].corr(method="spearman").iloc[0, -1] if len(features) > 1 else np.nan
            ablation.append({**row, "section": "performance", "scope": "integrated" if len(features) > 1 else "single",
                             "features": " | ".join(features), "train_spearman": corr})
        if name.startswith("tail:"):
            _, feature, side = name.split(":")
            directions.append({**row, "feature": feature, "side": side})
    for feature in DIRECTION_FEATURES:
        values = train[feature]
        counts, edges = np.histogram(values, bins=24)
        ablation.extend({**key, "section": "training_histogram", "features": feature,
                         "bin_left": left, "bin_right": right, "bin_count": int(count)}
                        for left, right, count in zip(edges[:-1], edges[1:], counts, strict=True))
        ablation.append({**key, "section": "training_quantiles", "features": feature, **cal.tail_stats(values)})
    corr = train[list(DIRECTION_FEATURES)].corr(method="spearman")
    ablation.extend({**key, "section": "training_correlation", "features": left,
                     "paired_feature": right, "train_spearman": corr.loc[left, right]}
                    for left, right in combinations(DIRECTION_FEATURES, 2))
    return fold_metrics, deltas, conditionals, ablation, directions


def _stability(train, held, random_seed, choices, chosen, key):
    relation, method, _ = choices["residual"].split(":")
    masks = {name: {} for name in STABILITY}
    for repeat in baseline.SEEDS:
        rng = np.random.default_rng(random_seed * 100 + repeat)
        idx = np.sort(rng.choice(len(train), int(0.9 * len(train)), replace=False))
        scores, *_ = bank(train.iloc[idx], held, random_seed * 10,
                          residuals=[(relation, method)], conditional=choices["conditional"] != "C0")
        if choices["conditional"] == "C0":
            scores["C0"] = scores["D4"]
        values = {**scores, "NESTED": _integration(scores, chosen["complement"], chosen["weight"], **choices),
                  "residual_selected": scores[choices["residual"]],
                  "conditional_selected": scores[choices["conditional"]]}
        for name in masks:
            masks[name][repeat] = cal.mask(held.UID, values[name])
    return _stability_table(key, held, masks, "outer_90pct_shared")


def _explain(train, held, scores, residual_details, choices, chosen, key):
    domains = ["D1", "D2", "D4", "D5"]
    rank = pd.DataFrame({name: scores[name] for name in domains}, index=held.index)
    centered = held[NUMERIC] - train[NUMERIC].median()
    iqr = (train[NUMERIC].quantile(0.75) - train[NUMERIC].quantile(0.25)).replace(0, np.nan)
    relation, method, _ = choices["residual"].split(":")
    residual = residual_details[(relation, method)]
    return pd.concat([held[["UID", "Type", *NUMERIC]], centered.div(iqr).add_prefix("train_iqr_deviation_"),
                      rank.add_prefix("calibrated_")], axis=1).assign(
        **key, score=scores["NESTED"], highest_domain=rank.idxmax(axis=1), configuration=chosen["configuration"],
        residual_score=scores["residual_selected"], conditional_score=scores["conditional_selected"],
        observed=residual["observed"], expected=residual["expected"], signed_residual=residual["residual"],
        nested_candidate=cal.mask(held.UID, scores["NESTED"]), b0_candidate=cal.mask(held.UID, scores["B0"]),
        b4_candidate=cal.mask(held.UID, scores["B4"]))


def evaluate_fold(seed, fold, train, held, references):
    """Run the fixed outer fold; no outer label is available to any configuration selector."""
    key = {"seed": seed, "fold": fold}
    random_seed = seed * 100 + fold
    choices, chosen, configurations, selection_cost = select(train, random_seed, key)
    fresh, costs, diagnostics, details, status, split = bank(train, held, random_seed * 10, detailed=True)
    scores = {**{code: references[column].to_numpy() for code, column in REFERENCES.items()}, **fresh}
    scores["NESTED"] = _integration(fresh, chosen["complement"], chosen["weight"], **choices)
    scores["residual_selected"] = fresh[choices["residual"]]
    scores["conditional_selected"] = fresh[choices["conditional"]]
    # Existing OOF exploration uses the saved D4 and calibrated global scores directly.
    screening = []
    for weight in WEIGHTS:
        score = weight * scores["B3"] + (1 - weight) * scores["B2"]
        for budget in cal.BUDGETS:
            screening.append({**key, "weight": weight, "budget": budget, "stage": "saved_oof_exploratory",
                              "complement": "B2", **metrics(held, score, budget)})
    if not np.allclose(0.7 * scores["B3"] + 0.3 * scores["B2"], scores["B4"], atol=1e-12, rtol=0):
        raise ValueError("Saved 70:30 OOF blend does not reproduce")
    complement = {"residual": choices["residual"], "conditional": choices["conditional"]}.get(
        chosen["complement"], chosen["complement"])
    nested_components = tuple(dict.fromkeys(("D4",) if chosen["weight"] == 1 else ("D4", complement)))
    costs["NESTED"] = {measure: sum(costs[name][measure] for name in nested_components)
                       for measure in ("fit_seconds", "score_seconds")}
    costs["NESTED"]["selection_seconds"] = selection_cost
    costs["residual_selected"] = costs[choices["residual"]]
    costs["conditional_selected"] = costs[choices["conditional"]]
    configurations.append({**key, "stage": "outer_fit", "selected": True, **split, **choices,
                           "configuration": chosen["configuration"], "complement": chosen["complement"],
                           "weight": chosen["weight"]})
    measures, deltas, typed, ablation, directions = _evaluate(train, held, key, scores, costs, status)
    residual = pd.concat([pd.DataFrame({**key, "UID": held.UID, "Type": held.Type, "relation": relation,
                                       "method": method, **values}) for (relation, method), values in details.items()],
                         ignore_index=True)
    trace = held[["UID", "split", "source_row", "Type", TARGET]]
    oof_columns = (*REFERENCES, *ABLATIONS, "D1", "D2", "D4", "D5", *TYPES, *STABILITY)
    oof = trace.assign(**key, type_calibration_status=status,
                      **{name: scores[name] for name in dict.fromkeys(oof_columns) if name in scores},
                      **{f"candidate_{name}": cal.mask(held.UID, scores[name]) for name in (*REFERENCES, *STABILITY)})
    return {"feature_ablation": ablation, "directional_tail_metrics": directions,
            "residual_diagnostics": [{**key, **split, **row} for row in diagnostics], "residual_scores": residual,
            "conditional_type_metrics": typed, "model_complementarity": list(_complements(held, scores, key)),
            "integration_screening": screening, "selected_configurations": configurations, "fold_metrics": measures,
            "paired_deltas": deltas, "candidate_stability": _stability(train, held, random_seed, choices, chosen, key),
            "candidate_explanations": _explain(train, held, scores, details, choices, chosen, key), "oof_scores": oof}