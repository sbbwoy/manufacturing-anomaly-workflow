"""Fold-local candidate budgets, calibrated ranks, and ensemble evaluation."""
from itertools import combinations
import math

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

import experiment_baseline_diagnostics as baseline
import experiment_model_comparison as models
from preprocess import NUMERIC

KEYS = ["seed", "fold", "UID"]
CLS = baseline.TARGET
PRIMARY = "ocsvm"
A0 = "a0_default"
A5 = "a5_default"
COMPONENTS = (PRIMARY, "iforest", "pca", "lof", "ae01")
REFIT = (PRIMARY, "iforest", "pca", "lof", A5, A0)
BUDGETS = (0.01, 0.03, 0.05, 0.10)
TARGET_BUDGET = 0.05
ENSEMBLES = {
    "E0": {PRIMARY: 1.0},
    "E1": {PRIMARY: 0.9, "iforest": 0.1},
    "E2": {PRIMARY: 0.7, "iforest": 0.3},
    "E3": {PRIMARY: 0.5, "iforest": 0.5},
    "E4": {PRIMARY: 0.3, "iforest": 0.7},
    "E5": {PRIMARY: 0.1, "iforest": 0.9},
    "E6": {"iforest": 1.0},
    "E7": {PRIMARY: 0.6, "iforest": 0.3, "pca": 0.1},
    "E8": {PRIMARY: 0.6, "iforest": 0.3, "lof": 0.1},
    "E9": {PRIMARY: 0.6, "iforest": 0.3, "ae01": 0.1},
    "E10": dict.fromkeys(COMPONENTS, 0.2),
}
# Define the confirmatory search before observing the exploratory outer scores.
NESTED = tuple(code for code, weights in ENSEMBLES.items() if "ae01" not in weights)
MODEL_IDS = {PRIMARY: models.TUNED, A0: models.DEFAULT, A5: models.DEFAULT,
             "iforest": "isolation_forest", "pca": "pca", "lof": "lof"}
CORE_METRICS = (*models.METRICS, "tp", "fp", "fn", "tn", "candidates")


def top_mask(uid, score, budget):
    """Choose ceil(budget × n) rows by descending score, then ascending UID."""
    values = np.asarray(score)
    if len(uid) == 0 or len(uid) != len(values) or not np.isfinite(values).all():
        raise ValueError("Expected nonempty aligned UID and finite score vectors")
    order = np.lexsort((np.asarray(uid), -values))
    mask = np.zeros(len(values), dtype=bool)
    mask[order[:math.ceil(len(values) * budget)]] = True
    return mask


def percentile(frame):
    """Return within-batch midrank percentiles; larger scores rank higher."""
    return (frame.rank(method="average") - 0.5) / len(frame)


def calibrated_rank(reference, score):
    """Map scores with an empirical CDF learned independently of those scores."""
    ordered = np.sort(np.asarray(reference))
    if not len(ordered) or not np.isfinite(ordered).all():
        raise ValueError("Calibration requires finite training scores")
    left = np.searchsorted(ordered, score, side="left")
    right = np.searchsorted(ordered, score, side="right")
    return (left + right) / (2 * len(ordered))


def cutoff(training_scores, budget):
    """Return the training upper-tail cutpoint. Fixed scoring includes ties."""
    scores = np.asarray(training_scores)
    if not len(scores) or not np.isfinite(scores).all():
        raise ValueError("Threshold requires finite training-only scores")
    k = math.ceil(len(scores) * budget)
    return float(np.partition(scores, len(scores) - k)[len(scores) - k])


def _blend(ranks, code):
    weights = ENSEMBLES[code]
    return ranks[list(weights)].dot(pd.Series(weights)).to_numpy()


def _metrics(frame, score, mask):
    return baseline._metrics(frame[CLS], np.asarray(score), np.asarray(mask))


def _type_rows(frame, score, flags, key):
    rows = []
    for kind, index in frame.groupby("Type", sort=True).indices.items():
        metrics = _metrics(frame.iloc[index], np.asarray(score)[index], np.asarray(flags)[index])
        cols = ("rows", "positives", "candidates", "recall_at_k", "fpr", "candidate_rate")
        rows.append({**key, "type": kind, **{m: metrics[m] for m in cols}})
    return rows


def _metrics_at(frame, score, budget):
    return _metrics(frame, score, top_mask(frame.UID, score, budget))


def budgets(frame, raw, key):
    result, types = [], []
    for model in raw:
        previous_budget, previous_k, previous_tp = 0, 0, 0
        for budget in BUDGETS:
            score = raw[model]
            flags = top_mask(frame.UID, score, budget)
            metrics = _metrics(frame, score, flags)
            extra_k = metrics["candidates"] - previous_k
            extra_tp = metrics["tp"] - previous_tp
            row_key = {**key, "model": model, "budget": budget, "method": "batch_rank"}
            result.append({**row_key, **metrics, "review_per_1000_observations": 1000 * flags.mean(),
                           "proxy_tp_per_1000_candidates": 1000 * metrics["precision_at_k"],
                           "previous_budget": previous_budget, "additional_candidates": extra_k,
                           "additional_proxy_tp": extra_tp,
                           "additional_reviews_per_proxy_tp": extra_k / extra_tp if extra_tp else np.nan})
            types.extend(_type_rows(frame, score, flags, {**row_key, "scope": "budget"}))
            previous_budget, previous_k, previous_tp = budget, metrics["candidates"], metrics["tp"]
    return result, types


def complementarity(frame, raw, key):
    records, correlations = [], []
    y = frame[CLS].to_numpy(dtype=bool)
    masks = {m: top_mask(frame.UID, raw[m], TARGET_BUDGET) for m in COMPONENTS}
    ranked = percentile(raw[list(COMPONENTS)])
    for a, b in combinations(COMPONENTS, 2):
        left, right = masks[a], masks[b]
        both, union = left & right, left | right
        one, two = left & ~right, right & ~left
        pair = {**key, "left": a, "right": b}
        records.append({**pair, "jaccard": models._jaccard(left, right),
                        "common_candidates": int(both.sum()), "left_only_candidates": int(one.sum()),
                        "right_only_candidates": int(two.sum()), "common_proxy_tp": int((both & y).sum()),
                        "left_only_proxy_tp": int((one & y).sum()), "right_only_proxy_tp": int((two & y).sum()),
                        "union_candidates": int(union.sum()), "union_proxy_tp": int((union & y).sum())})
        correlations.append({**pair, "spearman": ranked[a].corr(ranked[b])})
    return records, correlations, masks


def _predict(train, held, names, params):
    scores = {}
    for variant, members in (("A5", tuple(m for m in names if m != A0)), ("A0", (A0,) if A0 in names else ())):
        if not members:
            continue
        x, y = models._prepare(variant, train, held)
        for label in members:
            settings = params if label == PRIMARY else {}
            scores[label], *_ = models._fit_model(MODEL_IDS[label], x, y, **settings)
    return pd.DataFrame(scores, index=held.index)


def _inner(train, split_seed, params):
    splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=split_seed)
    evidence, predictions = [], []
    for fold, (fit, check) in enumerate(splitter.split(train, train[CLS]), 1):
        held = train.iloc[check]
        scores = _predict(train.iloc[fit], held, REFIT, params)
        predictions.append(scores)
        ranks = percentile(scores)
        for code in NESTED:
            metrics = _metrics_at(held, _blend(ranks, code), TARGET_BUDGET)
            evidence.append({"ensemble": code, "inner_fold": fold, **metrics})
    evidence = pd.DataFrame(evidence)
    table = evidence.groupby("ensemble", as_index=False).agg(
        inner_ap=("ap", "mean"), inner_ap_std=("ap", "std"), inner_f2=("f2", "mean"),
        inner_recall=("recall_at_k", "mean"), inner_precision=("precision_at_k", "mean"))
    table["component_count"] = table.ensemble.map(lambda x: len(ENSEMBLES[x]))
    top = table.inner_ap.max()
    eligible = table[table.inner_ap.ge(top - models.INNER_AP_MARGIN)]
    selected = eligible.sort_values(
        ["inner_f2", "inner_ap_std", "component_count", "inner_ap", "ensemble"],
        ascending=[False, True, True, False, True]).iloc[0].ensemble
    table["selected"] = table.ensemble.eq(selected)
    return pd.concat(predictions).loc[train.index], table, selected


def _stability(train, held, params, code, key, split_seed):
    masks = {model: {} for model in (*ENSEMBLES[code], PRIMARY, "iforest", "nested")}
    for seed in baseline.SEEDS:
        rng = np.random.default_rng(split_seed * 100 + seed)
        positions = np.sort(rng.choice(len(train), size=int(0.90 * len(train)), replace=False))
        names = [m for m in masks if m != "nested"]
        score = _predict(train.iloc[positions], held, names, params)
        ranks = percentile(score)
        score["nested"] = _blend(ranks, code)
        for model in masks:
            masks[model][seed] = top_mask(held.UID, score[model], TARGET_BUDGET)
    return models._stability_table(key, held, masks, "90pct_shared_training_subsample")


def _explanations(train, held, masks, selected_mask, code, ae_error, key):
    flags = pd.DataFrame(masks, index=held.index)
    flags["agreement_count"] = flags.sum(axis=1)
    flags["single_model_candidate"] = flags.agreement_count.eq(1)
    flags["nested_candidate"] = selected_mask
    flags = flags.loc[flags.agreement_count.gt(0) | flags.nested_candidate]
    raw = held.loc[flags.index, NUMERIC]
    median = train[NUMERIC].median()
    iqr = train[NUMERIC].quantile(0.75) - train[NUMERIC].quantile(0.25)
    raw_delta = raw - median
    deviations = raw_delta / iqr.where(iqr.gt(0))
    errors = ae_error.loc[flags.index]
    top = deviations.abs().idxmax(axis=1)
    result = pd.concat([held.loc[flags.index, models.TRACE], flags.add_prefix("flag_"),
                        raw.add_prefix("raw_"), raw_delta.add_prefix("raw_delta_"),
                        deviations.add_prefix("iqr_deviation_"),
                        errors.add_prefix("ae01_squared_error_")], axis=1)
    strongest = deviations.stack()
    result["largest_deviation_feature"] = top
    result["largest_signed_iqr_deviation"] = [strongest.get((uid, name), np.nan) for uid, name in top.items()]
    result["largest_ae01_error_feature"] = errors.idxmax(axis=1)
    return result.assign(**key, ensemble=code)


def evaluate_fold(seed, fold, train, held, raw, ae_errors, setting):
    """Evaluate one outer fold. Weight selection uses only its training population."""
    key = {"seed": seed, "fold": fold}
    budget_rows, types = budgets(held, raw, key)
    overlap, corr, masks = complementarity(held, raw, key)
    ranks = percentile(raw[list(COMPONENTS)])
    screened = {code: _blend(ranks, code) for code in ENSEMBLES}
    screening = [{**key, "ensemble": code, "component_count": len(ENSEMBLES[code]),
                  **_metrics_at(held, score, TARGET_BUDGET)} for code, score in screened.items()]

    params = {"nu": float(setting["nu"]), "gamma": models._gamma(setting["gamma"])}
    split_seed = seed * 100 + fold
    inner, weights, selected = _inner(train, split_seed, params)
    for label in COMPONENTS:
        weights["weight_" + label] = weights.ensemble.map(lambda code: ENSEMBLES[code].get(label, 0.0))
    weights = weights.assign(**key, inner_seed=split_seed, ocsvm_nu=params["nu"],
                             ocsvm_gamma=params["gamma"], parameter_source="EXP-005 inner trials")
    threshold_rows = []
    for budget in BUDGETS:
        for model in REFIT:
            threshold = cutoff(inner[model], budget)
            for method, cut, flags in (
                ("batch_rank", np.nan, top_mask(held.UID, raw[model], budget)),
                ("training_cutoff", threshold, raw[model].to_numpy() >= threshold),
            ):
                base_key = {**key, "model": model, "budget": budget, "method": method}
                threshold_rows.append({**base_key, "threshold": cut, "calibration_rows": len(inner),
                                       **_metrics(held, raw[model], flags)})
                types.extend(_type_rows(held, raw[model], flags, {**base_key, "scope": "threshold"}))

    mapped_training = pd.DataFrame({m: calibrated_rank(inner[m], inner[m]) for m in ENSEMBLES[selected]})
    mapped_held = pd.DataFrame({m: calibrated_rank(inner[m], raw[m]) for m in ENSEMBLES[selected]})
    fixed_score = _blend(mapped_held, selected)
    fixed_cut = cutoff(_blend(mapped_training, selected), TARGET_BUDGET)
    batch_score = screened[selected]
    batch_flags = top_mask(held.UID, batch_score, TARGET_BUDGET)
    fixed_flags = fixed_score >= fixed_cut
    nested = []
    for method, score, flags, threshold in (
        ("batch_rank", batch_score, batch_flags, np.nan),
        ("training_ecdf_top5", fixed_score, top_mask(held.UID, fixed_score, TARGET_BUDGET), np.nan),
        ("training_ecdf_cutoff", fixed_score, fixed_flags, fixed_cut),
    ):
        meta = {**key, "ensemble": selected, "method": method, "budget": TARGET_BUDGET}
        metrics = _metrics(held, score, flags)
        nested.append({**meta, "threshold": threshold, "component_count": len(ENSEMBLES[selected]),
                       "calibration_rows": len(inner), **metrics})
        types.extend(_type_rows(held, score, flags, {**meta, "model": "nested", "scope": "nested"}))

    comparable = [(code, "screening", score) for code, score in screened.items()]
    comparable.extend([(selected, "nested_batch_rank", batch_score),
                       (selected, "nested_training_ecdf_top5", fixed_score)])
    deltas = []
    references = {name: _metrics_at(held, raw[name], TARGET_BUDGET) for name in (PRIMARY, A0)}
    for code, scope, score in comparable:
        observed = _metrics_at(held, score, TARGET_BUDGET)
        for ref, expected in references.items():
            deltas.extend({**key, "ensemble": code, "scope": scope, "reference": ref, "metric": metric,
                           "value": observed[metric], "reference_value": expected[metric],
                           "delta": observed[metric] - expected[metric]} for metric in CORE_METRICS)
    explain = _explanations(train, held, masks, batch_flags, selected, ae_errors, key)
    oof = held[models.TRACE].assign(**key, **raw.add_prefix("score_").to_dict("series"),
                                  **{f"rank_score_{c}": s for c, s in screened.items()},
                                  selected_ensemble=selected, nested_batch_score=batch_score,
                                  nested_fixed_score=fixed_score, nested_batch_candidate=batch_flags,
                                  nested_fixed_candidate=fixed_flags, ocsvm_candidate=masks[PRIMARY])
    stable = _stability(train, held, params, selected, key, split_seed)
    return {"budget_metrics": budget_rows, "threshold_comparison": threshold_rows,
            "type_metrics": types, "model_complementarity": overlap, "rank_correlations": corr,
            "ensemble_screening": screening, "ensemble_nested_metrics": nested,
            "selected_weights": weights, "paired_deltas": deltas, "candidate_stability": stable,
            "candidate_explanations": explain, "oof_scores": oof}
