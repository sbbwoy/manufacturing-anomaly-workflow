"""Label-free feature, directional and conditional residual scores for EXP-013."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor, LinearRegression, QuantileRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from experiment_calibration_models import rank_correlation, signature
from experiment_calibration_nested import hold_calibration
from experiment_domain_models import DOMAINS, score_component
from preprocess import DERIVED, NUMERIC, PROCESS

AIR, TEMP, RPM, TORQUE, WEAR = PROCESS
DIFF, POWER, LOAD = DERIVED
ABLATIONS = {"A0": (TORQUE, LOAD), "A1": (TORQUE,), "A2": (LOAD,),
             "A3": (WEAR,), "A4": (TORQUE, WEAR)}
DIRECTION_FEATURES = (TORQUE, WEAR, LOAD, POWER, DIFF, RPM)
DIRECTIONS = ("two_sided", "upper", "lower")
RELATIONS = {"R1": (TEMP, (AIR,)), "R2": (RPM, (TORQUE,)),
             "R3": (TORQUE, (RPM,)), "R4": (TORQUE, (WEAR, "Type"))}
METHODS = ("linear", "huber", "quantile", "quadratic")
MODES = ("absolute", "upper", "lower", "mad", "interval")
TYPES = ("L", "M", "H")
MIN_FIT = 40
MIN_CAL = 20


def directional_tail(reference, values, side):
    """Return inclusive empirical -log tail probabilities with a one-count correction."""
    order = np.sort(np.asarray(reference, dtype=float))
    values = np.asarray(values, dtype=float)
    if not len(order) or not np.isfinite(order).all() or not np.isfinite(values).all():
        raise ValueError("Directional scoring requires a finite, nonempty reference and finite values")
    left = np.searchsorted(order, values, side="left")
    right = np.searchsorted(order, values, side="right")
    upper = (1 + len(order) - left) / (len(order) + 1)
    lower = (1 + right) / (len(order) + 1)
    probability = {"upper": upper, "lower": lower, "two_sided": np.minimum(1, 2 * np.minimum(upper, lower))}
    return -np.log(probability[side])


def smooth_ecdf(reference, values):
    """Map higher anomaly scores to higher learned midranks with one-count smoothing."""
    order = np.sort(np.asarray(reference, dtype=float))
    values = np.asarray(values, dtype=float)
    if not len(order) or not np.isfinite(order).all() or not np.isfinite(values).all():
        raise ValueError("Calibration requires a finite, nonempty reference and finite values")
    left = np.searchsorted(order, values, side="left")
    right = np.searchsorted(order, values, side="right")
    return (0.5 + (left + right) / 2) / (len(order) + 1)


def _matrix(frame, features):
    numeric = [frame[name].to_numpy(dtype=float) for name in features if name != "Type"]
    if "Type" in features:
        numeric.extend(frame.Type.eq(kind).to_numpy(dtype=float) for kind in ("M", "H"))
    return np.column_stack(numeric)


@dataclass
class ResidualFit:
    """Process-variable prediction and held-out residual calibration for one fitted model."""

    target: str
    features: tuple
    models: tuple
    center: float
    scale: float

    def predict(self, frame):
        matrix = _matrix(frame, self.features)
        return [self.center + self.scale * model.predict(matrix) for model in self.models]


def fit_residual(train, relation, method):
    """Fit only the specified process response and explanatory features."""
    target, features = RELATIONS[relation]
    x, y = _matrix(train, features), train[target].to_numpy(dtype=float)
    center, scale = y.mean(), y.std() or 1.0
    if method == "quantile":
        # Fixed regularization on standardized predictors and response.
        specs = tuple(QuantileRegressor(quantile=q, alpha=0.01, solver="highs")
                      for q in (0.5, 0.1, 0.9))
    else:
        specs = {"linear": (LinearRegression(),), "huber": (HuberRegressor(max_iter=500),),
                 "quadratic": (PolynomialFeatures(degree=2, include_bias=False), StandardScaler(),
                               Ridge(alpha=1.0))}[method]
    models = ([make_pipeline(StandardScaler(), estimator) for estimator in specs] if method == "quantile"
              else [make_pipeline(StandardScaler(), *specs)])
    for model in models:
        model.fit(x, (y - center) / scale)
    return ResidualFit(target, features, tuple(models), center, scale)


def _interval(cal_pred, cal_error, pred):
    """Estimate 10–90% residual bands in calibration-only predicted-value quartiles."""
    edges = np.unique(np.quantile(cal_pred, (0.25, 0.50, 0.75)))
    bins = np.searchsorted(edges, cal_pred, side="right")
    low, high = np.empty(len(pred)), np.empty(len(pred))
    for k in range(len(edges) + 1):
        local = cal_error[bins == k]
        lo, hi = np.quantile(local if len(local) >= MIN_CAL else cal_error, (0.1, 0.9))
        mask = np.searchsorted(edges, pred, side="right") == k
        low[mask], high[mask] = pred[mask] + lo, pred[mask] + hi
    return low, high


def residual_profile(model, calibration, evaluate):
    """Return raw residual scores for calibration and evaluation from the same model."""
    combined = pd.concat([calibration, evaluate])
    pred, *bounds = model.predict(combined)
    y = combined[model.target].to_numpy(dtype=float)
    error = y - pred
    n = len(calibration)
    cal_error = error[:n]
    center = np.median(cal_error)
    mad = 1.4826 * np.median(np.abs(cal_error - center))
    scale = mad or cal_error.std() or 1.0
    if bounds:
        # Monotone rearrangement of crossed conditional quantiles.
        low, high = np.minimum(*bounds), np.maximum(*bounds)
    else:
        low, high = _interval(pred[:n], cal_error, pred)
    scores = {"absolute": np.abs(error), "upper": error, "lower": -error,
              "mad": np.abs(error - center) / scale,
              "interval": np.maximum(0, np.maximum(low - y, y - high))}
    return scores, {"observed": y, "expected": pred, "residual": error, "low": low, "high": high}, float(mad)


def _component(method, features, fit, calibration, held):
    joined = pd.concat([calibration, held])
    score, cost = score_component(method, fit[list(features)], joined[list(features)])
    n = len(calibration)
    return smooth_ecdf(score[:n], score[n:]), cost


def _rtype(fit, calibration, held):
    start = perf_counter()
    model = fit_residual(fit, "R4", "huber")
    fit_seconds = perf_counter() - start
    start = perf_counter()
    scores, _, _ = residual_profile(model, calibration, held)
    calibrated = smooth_ecdf(scores["absolute"][:len(calibration)], scores["absolute"][len(calibration):])
    return calibrated, {"fit_seconds": fit_seconds, "score_seconds": perf_counter() - start}


def type_scores(fit, calibration, held):
    """Calibrate each Type with matching-model unseen scores; use pooled ranks for unsupported Types."""
    specs = {"C1": "empirical_tail", "C2": "robust_z", "C3": "ocsvm"}
    output, pooled, costs = {}, {}, {}
    for name, method in specs.items():
        pooled[name], costs[name] = _component(method, DOMAINS["D4"], fit, calibration, held)
    pooled["C4"], costs["C4"] = _rtype(fit, calibration, held)
    costs["C0"] = costs["C1"].copy()
    status = np.full(len(held), "pooled_unknown_type", dtype=object)
    output = {name: score.copy() for name, score in pooled.items()}
    for kind in TYPES:
        test = held.Type.eq(kind).to_numpy()
        if not test.any():
            continue
        xf, xc = fit.loc[fit.Type.eq(kind)], calibration.loc[calibration.Type.eq(kind)]
        if len(xf) < MIN_FIT or len(xc) < MIN_CAL:
            status[test] = "pooled_insufficient_type"
            continue
        status[test] = "type_specific"
        for name, method in specs.items():
            output[name][test], cost = _component(method, DOMAINS["D4"], xf, xc, held.loc[test])
            for field in ("fit_seconds", "score_seconds"):
                costs[name][field] += cost[field]
        output["C4"][test], cost = _rtype(xf, xc, held.loc[test])
        for field in ("fit_seconds", "score_seconds"):
            costs["C4"][field] += cost[field]
    return {"C0": pooled["C1"], **output}, status, costs


def bank(train, held, seed, detailed=False, residuals=None, conditional=True, basic=True):
    """Fit scorers without failure labels and score evaluation rows in their input order."""
    train = train[[*NUMERIC, "Type"]]
    held = held[[*NUMERIC, "Type"]]
    fit, calibration = hold_calibration(train, seed)
    if not train.index.is_unique or not held.index.is_unique or train.index.intersection(held.index).size:
        raise ValueError("Scoring requires disjoint unique training and evaluation UID indexes")
    scores, costs, diagnostic, details = {}, {}, [], {}
    n = len(calibration)
    if basic:
        for name, features in ABLATIONS.items():
            scores[name], costs[name] = score_component("empirical_tail", train[list(features)], held[list(features)])
        for feature in DIRECTION_FEATURES:
            for side in DIRECTIONS:
                start = perf_counter()
                name = f"tail:{feature}:{side}"
                scores[name] = directional_tail(train[feature], held[feature], side)
                costs[name] = {"fit_seconds": 0.0, "score_seconds": perf_counter() - start}
    for domain in ("D1", "D2", "D4", "D5"):
        scores[domain], costs[domain] = _component("empirical_tail", DOMAINS[domain], fit, calibration, held)
    status = None
    if conditional:
        typed, status, type_cost = type_scores(fit, calibration, held)
        scores.update(typed)
        costs.update(type_cost)
    for relation, method in (residuals if residuals is not None else
                             ((r, m) for r in RELATIONS for m in METHODS)):
        start = perf_counter()
        model = fit_residual(fit, relation, method)
        fit_time = perf_counter() - start
        start = perf_counter()
        profiles, observed, mad = residual_profile(model, calibration, held)
        mapped = {mode: smooth_ecdf(raw[:n], raw[n:]) for mode, raw in profiles.items()}
        elapsed = perf_counter() - start
        for mode, value in mapped.items():
            key = f"{relation}:{method}:{mode}"
            scores[key] = value
            costs[key] = {"fit_seconds": fit_time, "score_seconds": elapsed}
        if detailed:
            label = {"relation": relation, "method": method, "mad": mad}
            details[(relation, method)] = {**{k: v[n:] for k, v in observed.items()}, **mapped}
            for group, part in (("calibration", slice(0, n)), ("evaluation", slice(n, None))):
                errors = observed["residual"][part]
                for mode, raw in profiles.items():
                    values = raw[part]
                    diagnostic.append({**label, "cohort": group, "mode": mode, "rows": len(errors),
                                       "residual_median": np.median(errors), "residual_std": errors.std(),
                                       "raw_p05": np.quantile(values, 0.05), "raw_p95": np.quantile(values, 0.95),
                                       "raw_std": values.std(), "raw_unique": np.unique(values).size,
                                       "calibrated_unique": np.unique(smooth_ecdf(raw[:n], values)).size,
                                       "prediction_outside_interval": np.mean(profiles["interval"][part] > 0),
                                       "outside_calibration_range": np.mean(
                                           (values < raw[:n].min()) | (values > raw[:n].max())),
                                       "raw_vs_calibrated_spearman": rank_correlation(
                                           values, smooth_ecdf(raw[:n], values))})
    split = {"fit_rows": len(fit), "calibration_rows": n,
             "fit_uid_sha256": signature(fit.index), "calibration_uid_sha256": signature(calibration.index),
             **{f"fit_type_{k}": int(fit.Type.eq(k).sum()) for k in TYPES},
             **{f"calibration_type_{k}": int(calibration.Type.eq(k).sum()) for k in TYPES}}
    return scores, costs, diagnostic, details, status, split