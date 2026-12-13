"""Nested fold evaluation for engineering domains and fixed integrations."""
from itertools import combinations
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

import experiment_baseline_diagnostics as baseline
import experiment_model_comparison as models
import experiment_threshold_ensemble_core as prior
from experiment_domain_models import COMPONENTS, DOMAINS, METHODS, score_bank
from preprocess import NUMERIC

BUDGETS = prior.BUDGETS
INTEGRATIONS = ("G0", "G1", "G2", "G3", "G4")
FIXED = {domain: f"{domain}_ocsvm" for domain in DOMAINS}
TARGET = baseline.TARGET
METRICS = tuple(models.METRICS)
AP_MARGIN = 0.001
TOLERANCE = 1e-12


def calibrate(reference, scores):
    """Transform each score using its own training-only empirical CDF."""
    return pd.DataFrame({name: prior.calibrated_rank(reference[name], scores[name])
                         for name in scores}, index=scores.index)


def integrate(ranks, overall, method):
    """Aggregate calibrated domains. G0 retains uncalibrated ordering in callers."""
    if method == "G0":
        return np.asarray(overall)
    values = ranks.to_numpy()
    mean = values.mean(axis=1)
    if method == "G1":
        return values.max(axis=1)
    if method == "G2":
        return mean
    if method == "G3":
        return np.partition(values, -2, axis=1)[:, -2:].mean(axis=1)
    if method == "G4":
        return (np.asarray(overall) + mean) / 2
    raise ValueError(f"Unknown integration: {method}")


def _integrations(raw, rank, choices):
    domains = rank[list(choices.values())]
    return {code: integrate(domains, raw.G0 if code == "G0" else rank.G0, code)
            for code in INTEGRATIONS}


def _metrics(frame, scores, budget):
    mask = prior.top_mask(frame.UID, scores, budget)
    return baseline._metrics(frame[TARGET], scores, mask), mask


def _choices(rows, name):
    per_method = pd.DataFrame(rows).groupby(name, as_index=False).agg(
        inner_ap=("ap", "mean"), inner_ap_sd=("ap", "std"),
        inner_f2=("f2", "mean"), inner_recall=("recall_at_k", "mean"),
        inner_precision=("precision_at_k", "mean"))
    return per_method


def _choose(frame, name):
    top = frame.inner_ap.max()
    return frame.loc[frame.inner_ap.ge(top - AP_MARGIN)].sort_values(
        ["inner_f2", "inner_ap_sd", "inner_ap", name],
        ascending=[False, True, False, True]).iloc[0][name]


def _cross_fit(train, seed):
    """Cross-fit independent inner models and calibration models, without labels."""
    features = train[NUMERIC]
    partitions = list(KFold(n_splits=3, shuffle=True, random_state=seed).split(features))
    raw, solo, timings = [], [], []
    for fit, held in partitions:
        # Single-partner fits are shared by the two other inner calibrations.
        single, diag = score_bank(features.iloc[held], features.iloc[fit])
        solo.append(single)
        timings.extend(diag.values())
        paired, diag = score_bank(features.iloc[fit], features.iloc[held])
        raw.append(paired)
        timings.extend(diag.values())
    calibrated = []
    for i, scores in enumerate(raw):
        left, right = [j for j in range(3) if j != i]
        reference = pd.concat([solo[left].loc[raw[right].index], solo[right].loc[raw[left].index]])
        calibrated.append(calibrate(reference, scores))
    return pd.concat(raw).loc[train.index], list(zip(raw, calibrated, strict=True)), timings


def _select(train, inner):
    domain_records = []
    for _, ranks in inner:
        check = train.loc[ranks.index]
        for name, score in ranks.drop(columns="G0").items():
            domain_records.append({"component": name, **_metrics(check, score.to_numpy(), 0.05)[0]})
    domain = _choices(domain_records, "component")
    domain["domain"] = domain.component.str.split("_", n=1).str[0]
    selected = {d: _choose(rows, "component") for d, rows in domain.groupby("domain", sort=True)}
    domain["selected"] = domain.component.isin(selected.values())
    domain = domain.rename(columns={"component": "configuration"}).assign(level="domain")

    combined_records = []
    for raw, ranks in inner:
        check = train.loc[raw.index]
        for code, values in _integrations(raw, ranks, selected).items():
            combined_records.append({"configuration": code, **_metrics(check, values, 0.05)[0]})
    combined = _choices(combined_records, "configuration")
    reference = combined.set_index("configuration").loc["G0"]
    eligible = combined.loc[(combined.inner_ap > reference.inner_ap + TOLERANCE)
                            & (combined.inner_recall > reference.inner_recall + TOLERANCE)
                            & (combined.inner_precision >= reference.inner_precision - TOLERANCE)]
    chosen = _choose(eligible, "configuration") if not eligible.empty else "G0"
    combined["passes_inner_gate"] = combined.configuration.isin(eligible.configuration)
    combined["selected"] = combined.configuration.eq(chosen)
    combined["level"] = "integration"
    return selected, chosen, pd.concat([domain, combined], ignore_index=True)


def _charges(components, diagnostics):
    return {key: sum(diagnostics[m][key] for m in components)
            for key in ("fit_seconds", "score_seconds")}


def _needed(code, domain_map):
    if code == "G0":
        return ("G0",)
    return (*domain_map.values(), "G0") if code == "G4" else tuple(domain_map.values())


def _measures(frame, all_scores, costs, sources, key):
    rows, paired = [], []
    for budget in BUDGETS:
        ref, _ = _metrics(frame, all_scores["G0"], budget)
        for name, score in all_scores.items():
            code, profile = sources[name]
            metrics, flags = _metrics(frame, score, budget)
            meta = {**key, "model": name, "integration": code, "profile": profile, "budget": budget}
            rows.append({**meta, "scope": "overall", "type": "", **metrics, **costs[name]})
            paired.extend({**meta, "reference": "G0", "metric": m, "value": metrics[m],
                           "baseline_value": ref[m], "delta": metrics[m] - ref[m]} for m in METRICS)
            for kind, positions in frame.groupby("Type", sort=True).indices.items():
                group = frame.iloc[positions]
                stats = baseline._metrics(group[TARGET], score[positions], flags[positions])
                rows.append({**meta, "scope": "type", "type": kind, **stats})
    return rows, paired


def _domain_diagnostics(frame, canonical, raw, rank, training, selected, key):
    rows = []
    for profile, choices in (("fixed_ocsvm", FIXED), ("inner_selected", selected)):
        for a, b in combinations(DOMAINS, 2):
            left, right = rank[choices[a]], rank[choices[b]]
            left_mask = prior.top_mask(frame.UID, left, 0.05)
            right_mask = prior.top_mask(frame.UID, right, 0.05)
            y = frame[TARGET].to_numpy(dtype=bool)
            both, union = left_mask & right_mask, left_mask | right_mask
            rows.append({**key, "analysis": "pair", "profile": profile, "left": a, "right": b,
                         "left_method": choices[a], "right_method": choices[b],
                         "spearman": canonical[choices[a]].corr(canonical[choices[b]], method="spearman"),
                         "jaccard": models._jaccard(left_mask, right_mask),
                         "shared_candidates": int(both.sum()), "union_candidates": int(union.sum()),
                         "left_only_candidates": int((left_mask & ~right_mask).sum()),
                         "right_only_candidates": int((right_mask & ~left_mask).sum()),
                         "left_only_proxy_tp": int((left_mask & ~right_mask & y).sum()),
                         "right_only_proxy_tp": int((right_mask & ~left_mask & y).sum()),
                         "union_proxy_tp": int((union & y).sum())})
    for name in raw:
        rows.append({**key, "analysis": "calibration", "left_method": name,
                     "training_p05": training[name].quantile(0.05),
                     "training_p95": training[name].quantile(0.95),
                     "held_p05": raw[name].quantile(0.05), "held_p95": raw[name].quantile(0.95),
                     "ecdf_zero_rate": rank[name].eq(0).mean(), "ecdf_one_rate": rank[name].eq(1).mean()})
    return rows


def _stability(train, held, reference, selected, code, key):
    names = list(dict.fromkeys([*FIXED.values(), *_needed(code, selected), "G0"]))
    masks = {name: {} for name in (*INTEGRATIONS, "NESTED")}
    for seed in baseline.SEEDS:
        split_seed = (key["seed"] * 100 + key["fold"]) * 100 + seed
        rng = np.random.default_rng(split_seed)
        sampled = np.sort(rng.choice(len(train), size=int(0.9 * len(train)), replace=False))
        raw, _ = score_bank(train.iloc[sampled][NUMERIC], held[NUMERIC], names)
        ranks = calibrate(reference, raw)
        all_scores = _integrations(raw, ranks, FIXED)
        if code == "G0":
            all_scores["NESTED"] = raw.G0.to_numpy()
        else:
            all_scores["NESTED"] = integrate(ranks[list(selected.values())], ranks.G0, code)
        for name, value in all_scores.items():
            masks[name][seed] = prior.top_mask(held.UID, value, 0.05)
    return models._stability_table(key, held, masks, "90pct_shared_training_subsample")


def _explain(train, held, rank, selected, code, scores, key):
    raw = held[NUMERIC]
    median = train[NUMERIC].median()
    iqr = train[NUMERIC].quantile(0.75) - train[NUMERIC].quantile(0.25)
    delta = raw - median
    domain = rank[list(selected.values())].set_axis(list(DOMAINS), axis=1)
    base_mask = prior.top_mask(held.UID, scores["G0"], 0.05)
    new_mask = prior.top_mask(held.UID, scores["NESTED"], 0.05)
    return pd.concat([held[models.TRACE], raw.add_prefix("raw_"), delta.add_prefix("raw_delta_"),
                      (delta / iqr.where(iqr.gt(0))).add_prefix("iqr_deviation_"),
                      domain.add_prefix("domain_score_")], axis=1).assign(
        **key, integration=code, score=scores["NESTED"], highest_domain=domain.idxmax(axis=1),
        g0_score=scores["G0"], g0_candidate=base_mask, candidate=new_mask,
        candidate_difference=new_mask.astype(int) - base_mask.astype(int))


def evaluate_fold(seed, fold, train, held, stored):
    """Use held labels only after configurations and final scores have been computed."""
    key = {"seed": seed, "fold": fold}
    start = perf_counter()
    reference, inner, timings = _cross_fit(train, seed * 100 + fold)
    inner_seconds = perf_counter() - start
    domain_choice, code, selected = _select(train, inner)
    selected = selected.assign(**key, inner_seed=seed * 100 + fold,
                               inner_fit_banks=6, inner_model_fits=len(timings),
                               inner_fit_seconds=sum(t["fit_seconds"] for t in timings),
                               inner_score_seconds=sum(t["score_seconds"] for t in timings),
                               inner_wall_seconds=inner_seconds)

    raw, diagnostics = score_bank(train[NUMERIC], held[NUMERIC])
    baseline_error = float(np.max(np.abs(raw.G0.to_numpy() - stored.to_numpy())))
    if (baseline_error > 1e-9 or not np.array_equal(prior.top_mask(held.UID, raw.G0, 0.05),
                                                    prior.top_mask(held.UID, stored, 0.05))):
        raise ValueError(f"A5 G0 scores or candidates differ from EXP-007: seed {seed}, fold {fold}")
    raw["G0"] = stored
    rank = calibrate(reference, raw)
    scores = {name: rank[name].to_numpy() for name in COMPONENTS if name != "G0"}
    scores.update(_integrations(raw, rank, FIXED))
    scores["NESTED"] = _integrations(raw, rank, domain_choice)[code]
    costs = {name: diagnostics[name] for name in COMPONENTS}
    costs.update({g: _charges(_needed(g, FIXED), diagnostics) for g in INTEGRATIONS if g != "G0"})
    costs["NESTED"] = _charges(_needed(code, domain_choice), diagnostics)
    sources = {name: (name, "domain_only") for name in COMPONENTS}
    sources.update({g: (g, "exploratory_fixed") for g in INTEGRATIONS})
    sources["NESTED"] = (code, "inner_selected")

    result, paired = _measures(held, scores, costs, sources, key)
    domain = _domain_diagnostics(held, raw, raw, rank, reference, domain_choice, key)
    stable = _stability(train, held, reference, domain_choice, code, key)
    explanations = _explain(train, held, rank, domain_choice, code, scores, key)
    oof = pd.concat([held[models.TRACE], raw.add_prefix("raw_score_"),
                     rank.add_prefix("ecdf_score_")], axis=1).assign(
                         **key, **{g: scores[g] for g in INTEGRATIONS}, NESTED=scores["NESTED"],
                         selected_integration=code,
                         baseline_candidate=explanations.g0_candidate, candidate=explanations.candidate)
    return {"fold_metrics": result, "paired_deltas": paired, "domain_correlations": domain,
            "candidate_stability": stable, "selected_configurations": selected,
            "candidate_explanations": explanations, "domain_scores": oof,
            "baseline_error": baseline_error}
