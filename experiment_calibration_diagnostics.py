"""Controlled size, composition and density diagnostics within external training."""
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

import experiment_calibration_models as cal
import experiment_model_comparison as prior
from experiment_baseline_diagnostics import SEEDS, TARGET
from experiment_domain_models import DOMAINS
from preprocess import NUMERIC


def control_split(frame, seed):
    """Reserve common diagnostic and calibration rows without labels."""
    order = np.random.default_rng(seed).permutation(len(frame))
    reserved = int(0.15 * len(frame))
    if reserved < 2:
        raise ValueError("Control split requires at least two rows in each reservation")
    diag = frame.iloc[np.sort(order[:reserved])]
    ref = frame.iloc[np.sort(order[reserved:2 * reserved])]
    pool = frame.iloc[np.sort(order[2 * reserved:])]
    return pool, ref, diag


def nested_positions(size, seed):
    """Make nested 1/2 and 2/3 prefixes plus a common full fit."""
    if size < 6:
        raise ValueError("Nested size control requires at least six training rows")
    order = np.random.default_rng(seed).permutation(size)
    return {"half": np.sort(order[:size // 2]), "two_thirds": np.sort(order[:2 * size // 3]),
            "full": np.arange(size)}


def density(train, held, key):
    """Compare distance to training center and non-self k-NN reference distances."""
    output = []
    for name, features in DOMAINS.items():
        x, y = train[list(features)], held[list(features)]
        scaler = StandardScaler()
        tx, hy = scaler.fit_transform(x), scaler.transform(y)
        k = min(10, len(tx) - 1)
        near = NearestNeighbors(n_neighbors=k).fit(tx)
        # With no query matrix, sklearn excludes each observation's own index.
        self_excluded = near.kneighbors(X=None, return_distance=True)[0][:, -1]
        outside = near.kneighbors(hy, return_distance=True)[0][:, -1]
        for quantity, fitted, unseen in (("center_distance", np.linalg.norm(tx, axis=1),
                                          np.linalg.norm(hy, axis=1)),
                                         ("knn_kth_distance", self_excluded, outside)):
            median = float(np.median(fitted))
            for scope, value in (("fit", fitted), ("diagnostic", unseen)):
                output.append({**key, "domain": name, "scope": scope, "quantity": quantity,
                               "k": k if quantity == "knn_kth_distance" else np.nan,
                               "rows": len(value), "reference_median": median,
                               "at_or_below_fit_median": float(np.mean(value <= median)),
                               **cal.tail_stats(value)})
        for feature in features:
            for scope, value in (("fit", x[feature]), ("diagnostic", y[feature])):
                stats = cal.tail_stats(value)
                output.append({**key, "domain": name, "scope": scope, "quantity": feature,
                               "rows": len(value), "iqr": stats["p75"] - stats["p25"], **stats})
    return output


def _distribution(rows, key, group, scores, ecdf):
    decision, samples, _ = scores
    for name, values in (("anomaly", -decision), ("decision_function", decision),
                         ("score_samples", samples), ("ecdf", ecdf)):
        rows.append({**key, "population": group, "score_kind": name, "rows": len(values),
                     **cal.tail_stats(values)})


def diagnose(train, seed, fold):
    """Run C1–C4 without any outer evaluation rows or labels in model fitting."""
    key = {"seed": seed, "fold": fold}
    split = seed * 100 + fold
    pool, ref, diag = control_split(train, split)
    numeric, ref_numeric, diag_numeric = (part[NUMERIC] for part in (pool, ref, diag))
    distributions, sizes, composition = [], [], []
    for domain in DOMAINS:
        relevant = {size: {} for size in ("half", "two_thirds")}
        for repeat in SEEDS:
            positions = nested_positions(len(pool), split * 100 + repeat)
            small_ref = None
            for size, idx in positions.items():
                if size == "full" and repeat != SEEDS[0]:
                    continue  # Identical fit rows and settings; full fit is shared.
                fit_data = numeric.iloc[idx]
                model = cal.fit_domain(fit_data, domain)
                fitted = model.audit_scores(fit_data)
                reference = model.audit_scores(ref_numeric)
                held = model.audit_scores(diag_numeric)
                ref_model_scores = -reference[0]
                fit_scores, held_scores = -fitted[0], -held[0]
                if small_ref is None:
                    small_ref = ref_model_scores
                params = model.metadata()
                base = {**key, "domain": domain, "size": size, "sample_seed": repeat,
                        "train_uid_sha256": cal.signature(fit_data.index),
                        "diagnostic_uid_sha256": cal.signature(diag.index),
                        "calibration_uid_sha256": cal.signature(ref.index),
                        **params, "held_outside_boundary": float(np.mean(held[0] < 0)),
                        "fit_outside_boundary": float(np.mean(fitted[0] < 0)),
                        "offset_identity_max_error": max(fitted[2], reference[2], held[2]),
                        "dual_identity_abs_error": abs(params["dual_sum"] - params["nu_n_train"])}
                if size != "full":
                    relevant[size][repeat] = cal.mask(diag.UID, held_scores)
                for regime, ref_values in (("matched", ref_model_scores), ("half_size_reference", small_ref),
                                           ("fit_in_sample", fit_scores)):
                    mapped = cal.calibrated_rank(ref_values, held_scores)
                    sizes.append({**base, "reference_regime": regime, "reference_rows": len(ref_values),
                                  **cal.endpoints(ref_values, held_scores, mapped),
                                  **cal.tail_stats(held_scores, "raw_"),
                                  **cal.tail_stats(mapped, "ecdf_")})
                aligned = cal.calibrated_rank(ref_model_scores, held_scores)
                dist_key = {**key, "domain": domain, "size": size, "sample_seed": repeat,
                            "n_train": len(fit_data),
                            "contrast": "C1_same_model" if size == "full" else "C2_nested_size"}
                _distribution(distributions, dist_key, "diagnostic", held, aligned)
                if size == "full":
                    _distribution(distributions, dist_key, "fit", fitted,
                                  cal.calibrated_rank(ref_model_scores, fit_scores))
                    # Proxy groups are used after the common model has scored them.
                    for column in ("Type", TARGET):
                        for kind, idx_group in diag.groupby(column, sort=True).indices.items():
                            data = (held[0][idx_group], held[1][idx_group], held[2])
                            _distribution(distributions,
                                          {**dist_key, "contrast": "C4_observed_groups"},
                                          f"{column}={kind}", data, aligned[idx_group])
        for size, masks in relevant.items():
            for a, b in combinations(SEEDS, 2):
                left, right = masks[a], masks[b]
                composition.append({**key, "model": domain, "scheme": "C3_same_size_sample_composition",
                                    "size": size, "seed_a": a, "seed_b": b, "eval_rows": len(diag),
                                    "intersection": int(np.count_nonzero(left & right)),
                                    "union": int(np.count_nonzero(left | right)),
                                    "jaccard": prior._jaccard(left, right)})
    return {"score_distribution": distributions, "score_scale_diagnostics": sizes,
            "feature_density_diagnostics": density(pool, diag, key), "candidate_stability": composition}
