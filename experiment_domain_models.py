"""Label-free scoring methods for overlapping manufacturing process domains."""
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.covariance import MinCovDet
from sklearn.preprocessing import StandardScaler

import experiment_model_comparison as models
from preprocess import DERIVED, NUMERIC, PROCESS

DOMAINS = {
    "D1": (PROCESS[0], PROCESS[1], DERIVED[0], PROCESS[2]),
    "D2": (DERIVED[1],),
    "D3": (PROCESS[4],),
    "D4": (PROCESS[3], DERIVED[2]),
    "D5": (PROCESS[2], PROCESS[3]),
}
METHODS = ("robust_z", "empirical_tail", "ocsvm", "isolation_forest", "mahalanobis")
COMPONENTS = {f"{d}_{m}": (features, m) for d, features in DOMAINS.items() for m in METHODS}
COMPONENTS["G0"] = (tuple(NUMERIC), "ocsvm")
BASE_PARAMETERS = {"nu": 0.03, "gamma": 0.01}
RANK_RTOL = 1e-10
MCD_SUPPORT = 0.75
MCD_MIN_ROWS = 10


def _robust_fit(x):
    center = np.median(x, axis=0)
    mad = 1.4826 * np.median(np.abs(x - center), axis=0)
    scale = np.where(mad > 0, mad, np.where(np.ptp(x, axis=0) > 0, x.std(axis=0), 0.0))
    return center, scale, int((mad == 0).sum()), int((scale == 0).sum())


def _robust_apply(x, center, scale):
    distance = np.abs(x - center)
    return np.divide(distance, scale, out=(distance > 0).astype(float), where=scale > 0)


def _robust_distance(x):
    scaler = StandardScaler()
    scaled = scaler.fit_transform(x)
    _, values, directions = np.linalg.svd(scaled, full_matrices=False)
    rank = int((values > values[0] * RANK_RTOL).sum())
    projection = directions[:rank].T
    if rank and len(x) >= max(MCD_MIN_ROWS, 2 * rank + 1):
        try:
            model = MinCovDet(random_state=42, support_fraction=MCD_SUPPORT).fit(scaled @ projection)
            eigenvalues = np.linalg.eigvalsh(np.atleast_2d(model.covariance_))
            if eigenvalues.min() > RANK_RTOL * eigenvalues.max():
                return (lambda y: model.mahalanobis(scaler.transform(y) @ projection)), rank, "mcd"
        except (ValueError, np.linalg.LinAlgError):
            pass  # An unusable robust fit has the same documented fallback as a singular fit.
    center, scale, _, _ = _robust_fit(x)
    return (lambda y: np.square(_robust_apply(y, center, scale)).sum(axis=1)), rank, "robust_diagonal"


def score_component(method, train, held):
    """Fit one scorer from numeric training rows only and return high-tail held scores and diagnostics."""
    x, y = np.asarray(train, dtype=float), np.asarray(held, dtype=float)
    if (x.ndim != 2 or y.ndim != 2 or not len(x) or not len(y) or x.shape[1] != y.shape[1]
            or not x.shape[1] or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("Expected aligned nonempty finite numeric training and evaluation matrices")
    fit_start = perf_counter()
    effective_rank, fallback, zero_mad, constants = x.shape[1], "none", 0, 0
    if method == "robust_z":
        center, scale, zero_mad, constants = _robust_fit(x)
        score = lambda z: _robust_apply(z, center, scale).max(axis=1)
    elif method == "empirical_tail":
        center = np.median(x, axis=0)
        orders = np.sort(np.abs(x - center), axis=0)

        def score(z):
            distance = np.abs(z - center)
            left = np.column_stack([np.searchsorted(orders[:, j], distance[:, j], side="left")
                                    for j in range(x.shape[1])])
            return (-np.log((len(x) + 1 - left) / (len(x) + 1))).max(axis=1)

    elif method == "mahalanobis":
        score, effective_rank, fallback = _robust_distance(x)
    elif method in {"ocsvm", "isolation_forest"}:
        prep = StandardScaler()
        fit = prep.fit_transform(x)
        prep_seconds = perf_counter() - fit_start
        eval_start = perf_counter()
        evaluated = prep.transform(y)
        transform_seconds = perf_counter() - eval_start
        model_name = models.TUNED if method == "ocsvm" else method
        kwargs = BASE_PARAMETERS if method == "ocsvm" else {}
        values, _, fit_seconds, score_seconds = models._fit_model(model_name, fit, evaluated, **kwargs)
        return values, {"fit_seconds": prep_seconds + fit_seconds,
                        "score_seconds": transform_seconds + score_seconds,
                        "covariance_rank": np.nan, "fit_status": "none",
                        "zero_mad_features": 0, "constant_features": 0}
    else:
        raise ValueError(f"Unknown domain score method: {method}")
    fit_seconds = perf_counter() - fit_start
    eval_start = perf_counter()
    values = score(y)
    if not np.isfinite(values).all():
        raise ValueError(f"{method} produced nonfinite scores")
    return values, {"fit_seconds": fit_seconds, "score_seconds": perf_counter() - eval_start,
                    "covariance_rank": effective_rank if method == "mahalanobis" else np.nan,
                    "fit_status": fallback, "zero_mad_features": zero_mad, "constant_features": constants}


def score_bank(train, held, keys=tuple(COMPONENTS)):
    """Score requested components. Only process-feature columns reach an estimator."""
    if list(train.columns) != NUMERIC or list(held.columns) != NUMERIC:
        raise ValueError("Score bank accepts only the eight process features")
    columns, diagnostics = {}, {}
    for name in keys:
        members, method = COMPONENTS[name]
        columns[name], diagnostics[name] = score_component(method, train[list(members)], held[list(members)])
    return pd.DataFrame(columns, index=held.index), diagnostics
