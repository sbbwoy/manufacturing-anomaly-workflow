"""Fold evaluation, fixed-budget contrasts, and stability for EXP-012."""
import numpy as np
import pandas as pd

import experiment_calibration_diagnostics as controls
import experiment_calibration_models as cal
import experiment_calibration_nested as nested
import experiment_model_comparison as prior
from experiment_baseline_diagnostics import SEEDS
from experiment_domain_models import DOMAINS, score_component
from experiment_domain_evaluation import integrate
from preprocess import NUMERIC

A5 = "A5_OCSVM"
OLD = "EXP011_NESTED"
CONTROL = "frozen_Q0_G3"
CALIBRATED = "calibration_only"
TUNED = "tuning_only"
COMBINED = "calibration_and_tuning"
D4 = "D4_empirical_tail"
CENTER = "D4_centered"
POLICIES = (A5, OLD, CONTROL, CALIBRATED, TUNED, COMBINED, D4, CENTER)


def _tail_scores(train, held):
    return score_component("empirical_tail", train[list(DOMAINS["D4"])],
                           held[list(DOMAINS["D4"])])


def _d4_reference(train, seed):
    parts = [_tail_scores(train.iloc[fit], train.iloc[check])[0]
             for fit, check in nested.partitions(train, seed)]
    return np.concatenate(parts)


def _cost(profile_costs, method, names=tuple(DOMAINS)):
    fitted, timers = profile_costs[int(method in cal.SPLIT)]
    return {"fit_seconds": sum(fitted[m].fit_seconds for m in names),
            "score_seconds": sum(timers[m] for m in names)}


def _g3(scores):
    return integrate(scores[list(DOMAINS)], scores.G0, "G3")


def _calibration_rows(held, profiles, costs, key):
    rows, distributions = [], []
    for method, mapped in profiles.mapped.items():
        reference = profiles.references[method]
        scored = profiles.raw[method]
        mapped_ref = profiles.mapped_references[method]
        integrated = nested.integrations(mapped)
        raw_integrations = nested.integrations(scored)
        reference_integrations = nested.integrations(mapped_ref)
        entries = [(name, mapped[name].to_numpy(), scored[name].to_numpy(),
                    mapped_ref[name], reference[name], (name,)) for name in scored]
        entries.extend((name, values, raw_integrations[name], reference_integrations[name],
                        nested.integrations(reference)[name],
                        (*DOMAINS, "G0") if name == "G4" else tuple(DOMAINS))
                       for name, values in integrated.items())
        for name, score, raw, ref, raw_ref, components in entries:
            at_five = cal.mask(held.UID, score)
            raw_at_five = cal.mask(held.UID, raw)
            identity = {**key, "calibration": method, "component": name,
                        "fit_regime": "fit_calibration_split" if method in cal.SPLIT else "full_outer_train",
                        "reference_rows": len(ref)}
            scale = cal.endpoints(raw_ref, raw, score)
            costs_row = _cost(costs, method, components)
            for budget in cal.BUDGETS:
                threshold, rate = cal.fixed_rate(ref, score, budget)
                rows.append({**identity, "budget": budget, "threshold": threshold, "fixed_candidate_rate": rate,
                             "spearman_vs_raw": cal.rank_correlation(raw, score),
                             "top5_jaccard_vs_raw": prior._jaccard(at_five, raw_at_five),
                             "raw_ap": nested.metrics(held, raw, budget)["ap"],
                             **scale, **cal.tail_stats(raw, "raw_"), **cal.tail_stats(score, "mapped_"),
                             **nested.metrics(held, score, budget), **costs_row})
            if name in DOMAINS:
                for label, values in (("transformation_input", raw), ("mapped", score)):
                    distributions.append({**identity, "contrast": "outer_calibration", "population": "outer_held",
                                          "domain": name, "score_kind": label, "rows": len(values),
                                          **cal.tail_stats(values)})
    return rows, distributions


def _policy_rows(held, scores, cost, key):
    records, paired = [], []
    for budget in cal.BUDGETS:
        reference = {model: nested.metrics(held, scores[model], budget) for model in (A5, OLD, CONTROL)}
        for model, score in scores.items():
            observed = nested.metrics(held, score, budget)
            label = {**key, "model": model, "budget": budget}
            records.append({**label, "type": "", "scope": "overall", **observed, **cost.get(model, {})})
            for ref, metrics in reference.items():
                paired.extend({**label, "reference": ref, "metric": name,
                               "value": observed[name], "reference_value": metrics[name],
                               "delta": observed[name] - metrics[name]} for name in prior.METRICS)
            flags = cal.mask(held.UID, score, budget)
            for kind, idx in held.groupby("Type", sort=True).indices.items():
                typed = nested.baseline._metrics(held.iloc[idx][nested.TARGET], score[idx], flags[idx])
                records.append({**label, "type": kind, "scope": "type", **typed})
    return records, paired


def _stability(train, held, seed, key, method, params, base_ref, tuning_ref, d4_ref):
    masks = {name: {} for name in POLICIES if name != OLD}
    for repeat in SEEDS:
        rng = np.random.default_rng(seed * 100 + repeat)
        positions = np.sort(rng.choice(len(train), size=int(0.9 * len(train)), replace=False))
        sampled = train.iloc[positions]
        compare = tuple(dict.fromkeys(("Q0", method)))
        base, _, _, raw = nested.outer_profiles(sampled, held, seed * 10, {}, base_ref, compare)
        tuned, *_ = nested.outer_profiles(sampled, held, seed * 10, params, tuning_ref, compare)
        tail, _ = _tail_scores(sampled, held)
        d4 = cal.calibrated_rank(d4_ref, tail)
        values = {A5: raw.G0, CONTROL: _g3(base.mapped["Q0"]),
                  CALIBRATED: _g3(base.mapped[method]), TUNED: _g3(tuned.mapped["Q0"]),
                  COMBINED: _g3(tuned.mapped[method]), D4: d4}
        values[CENTER] = 0.7 * d4 + 0.3 * values[COMBINED]
        for name, score in values.items():
            masks[name][repeat] = cal.mask(held.UID, score)
    return prior._stability_table(key, held, masks, "outer_90pct_shared")


def evaluate_fold(seed, fold, train, held, references):
    """Perform diagnostics and inner selection before using the external evaluation fold."""
    key = {"seed": seed, "fold": fold}
    rng_seed = seed * 100 + fold
    results = controls.diagnose(train, seed, fold)
    _, _, diagnostic = controls.control_split(train, rng_seed)
    chosen, selection, frozen_ref = nested.select_calibration(train, rng_seed)
    base, full, reduced, raw = nested.outer_profiles(train, held, rng_seed * 10, {}, frozen_ref)
    d4_ref = _d4_reference(train, rng_seed)
    d4_raw, d4_cost = _tail_scores(train, held)
    d4 = cal.calibrated_rank(d4_ref, d4_raw)
    verify = {"A5": np.max(np.abs(raw.G0 - references.G0)),
              "EXP011_G3": np.max(np.abs(_g3(base.mapped["Q0"]) - references.G3)),
              "D4": np.max(np.abs(d4 - references.ecdf_score_D4_empirical_tail))}
    # Empirical ties are discrete; compare the preserved candidate order as well as values.
    if any(value > 1e-9 for value in verify.values()) or not np.array_equal(
            cal.mask(held.UID, raw.G0), references.baseline_candidate):
        raise ValueError(f"EXP-011 references do not reproduce in seed={seed} fold={fold}: {verify}")
    params, tuning = nested.select_parameters(train, diagnostic, rng_seed)
    tuned_ref = nested.tuned_references(train, rng_seed, params, frozen_ref)
    tuned, tuned_full, tuned_reduced, _ = nested.outer_profiles(
        train, held, rng_seed * 10, params, tuned_ref, tuple(dict.fromkeys(("Q0", chosen))))
    scores = {A5: references.G0.to_numpy(), OLD: references.NESTED.to_numpy(),
              CONTROL: _g3(base.mapped["Q0"]), CALIBRATED: _g3(base.mapped[chosen]),
              TUNED: _g3(tuned.mapped["Q0"]), COMBINED: _g3(tuned.mapped[chosen]), D4: d4}
    scores[CENTER] = 0.7 * d4 + 0.3 * scores[COMBINED]
    cost = {A5: _cost((full, reduced), "Q0", ("G0",)), CONTROL: _cost((full, reduced), "Q0"),
            CALIBRATED: _cost((full, reduced), chosen), TUNED: _cost((tuned_full, tuned_reduced), "Q0"),
            COMBINED: _cost((tuned_full, tuned_reduced), chosen)}
    cost[D4] = {m: d4_cost[m] for m in ("fit_seconds", "score_seconds")}
    cost[CENTER] = {m: cost[COMBINED][m] + cost[D4][m] for m in cost[D4]}
    measures, paired = _policy_rows(held, scores, cost, key)
    cal_rows, outer_dists = _calibration_rows(held, base, (full, reduced), key)
    results["score_distribution"].extend(outer_dists)
    results["candidate_stability"].extend(_stability(train, held, rng_seed, key, chosen, params, frozen_ref,
                                                     tuned_ref, d4_ref))
    config = [{**key, "stage": "calibration", **r} for r in selection.to_dict("records")]
    config.extend({**key, "stage": "tuning", "domain": domain, "selected": True,
                   "nu": params[domain]["nu"], "gamma": params[domain]["gamma"],
                   "calibration": "Q2_grid_selection"} for domain in DOMAINS)
    boundary = []
    for domain in DOMAINS:
        for profile, estimates in (("baseline_full", full[0]), ("tuned_full", tuned_full[0])):
            model = estimates[domain]
            signed = model.decision(held[NUMERIC])
            boundary.append({**key, "domain": domain, "profile": profile,
                             **model.metadata(), "held_outside_boundary": float(np.mean(signed < 0)),
                             **cal.tail_stats(-signed, "anomaly_")})
    oof = pd.concat([held[prior.TRACE], raw.add_prefix("anomaly_"),
                     base.mapped["Q0"].add_prefix("q0_")], axis=1).assign(
                         **key, **scores, selected_calibration=chosen,
                         **{f"candidate_{name}": cal.mask(held.UID, score) for name, score in scores.items()})
    return {**results, "calibration_metrics": cal_rows, "tuning_results": tuning.assign(**key),
            "selected_configurations": config, "boundary_diagnostics": boundary,
            "fold_metrics": measures, "paired_deltas": paired, "oof_scores": oof,
            "reference_errors": verify}
