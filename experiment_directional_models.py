"""Training-only score families for EXP-014."""
from itertools import product
from time import perf_counter
import random

import numpy as np
from scipy.special import log_ndtr, logsumexp, ndtr
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from experiment_residual_models import TORQUE, LOAD, POWER, DIFF, RPM, WEAR, directional_tail
from experiment_calibration_nested import partitions
from experiment_calibration_models import mask
from experiment_domain_models import score_component
from preprocess import NUMERIC

D4 = [TORQUE, LOAD]
SIDES = {TORQUE: "two_sided", LOAD: "upper", POWER: "two_sided", DIFF: "lower",
         RPM: "two_sided", WEAR: "upper"}
EXTRA = {"M1": [POWER], "M2": [DIFF], "M3": [POWER, DIFF], "M4": [RPM], "M5": [WEAR]}
BANDS = tuple(product(("Scott", "Silverman"), (0.75, 1., 1.25)))
RATES = (0., .01, .03, .05)


def combine(parts, rule):
    """Reject duplicate components before applying a fixed fusion rule."""
    if any(np.array_equal(a, b) for i, a in enumerate(parts) for b in parts[:i]):
        raise ValueError("Duplicate component")
    values = np.stack(parts)
    if rule == "max":
        return values.max(axis=0)
    if rule == "top2":
        return np.sort(values, axis=0)[-2:].mean(axis=0)
    weights = np.array([.7] + [.3 / (len(parts) - 1)] * (len(parts) - 1))
    weighted = values * weights[:, None]
    return weighted.max(axis=0) if rule == "wmax" else weighted.sum(axis=0)


def kde(x, y, bandwidth, side):
    """Evaluate Gaussian mixtures in log space, collapsing exact repetitions."""
    support, counts = np.unique(x, return_counts=True)
    values, inverse = np.unique(y, return_inverse=True)
    logw = np.log(counts / len(x))
    if bandwidth <= 0 or not np.isfinite(bandwidth):
        raise ValueError("Invalid KDE bandwidth")
    blocks = []
    for start in range(0, len(values), 128):
        z = (values[start:start+128, None] - support) / bandwidth
        density = np.log(bandwidth * np.sqrt(2*np.pi)) - logsumexp(logw - .5*z*z, axis=1)
        tails = []
        for sign in (1, -1):
            prob = ndtr(sign*z) @ (counts / len(x))
            small = prob < 1e-280
            result = np.empty_like(prob)
            result[~small] = -np.log(prob[~small])
            result[small] = -logsumexp(logw + log_ndtr(sign*z[small]), axis=1)
            tails.append(result)
        lower, upper = tails
        both = np.maximum(0, np.maximum(lower, upper) - np.log(2))
        blocks.append(np.column_stack([density, both, {"two_sided": both, "upper": upper, "lower": lower}[side]]))
    return np.vstack(blocks)[inverse].T


def _joint(train, held, bandwidth):
    # Exact joint Gaussian mixture. Sum over training points grouped by torque.
    x, y = train[D4].to_numpy(), held[D4].to_numpy()
    torque, group = np.unique(x[:, 0], return_inverse=True)
    density = np.zeros(len(y))
    for i, value in enumerate(torque):
        dx = (y[:, 0] - value) / bandwidth[0]
        dy = (y[:, 1, None] - x[group == i, 1]) / bandwidth[1]
        density += np.exp(-.5*dx**2) * np.exp(-.5*dy**2).sum(axis=1)
    score = np.empty_like(density)
    ok = density > 1e-280
    score[ok] = -np.log(density[ok])
    for i in np.flatnonzero(~ok):
        score[i] = -logsumexp(-.5 * (((x-y[i])/bandwidth)**2).sum(axis=1))
    return score + np.log(len(x)*2*np.pi*np.prod(bandwidth))


def _robust_score(train, held, model):
    if model == "tail":
        return score_component("empirical_tail", train[D4], held[D4])[0]
    scaler = StandardScaler().fit(train[NUMERIC])
    svm = OneClassSVM(nu=.03, gamma=.01).fit(scaler.transform(train[NUMERIC]))
    return -svm.decision_function(scaler.transform(held[NUMERIC])) / svm.dual_coef_.sum()


def exclusions(train, model, seed):
    """Score each training UID out of fold, on a normalized scale."""
    raw = np.empty(len(train))
    for a, b in partitions(train, seed):
        raw[b] = _robust_score(train.iloc[a], train.iloc[b], model)
    return raw


def forests(train, held):
    """Compare fixed axis-aligned and full-extension forests on identical matrices."""
    import eif_old
    for name, columns in (("A5", NUMERIC), ("D4", D4), ("D4P", D4+[POWER])):
        scaler = StandardScaler().fit(train[columns])
        x, y = scaler.transform(train[columns]), scaler.transform(held[columns])
        for method in ("IF", "EIF"):
            random.seed(42)
            np.random.seed(42)
            start = perf_counter()
            if method == "IF":
                model = IsolationForest(n_estimators=200, max_samples=256, random_state=42, n_jobs=1).fit(x)
            else:
                model = eif_old.iForest(x, 200, 256, ExtensionLevel=len(columns)-1)
            fitted = perf_counter()
            score = -model.score_samples(y) if method == "IF" else model.compute_paths(X_in=y)
            yield f"{method}:{name}", score, fitted-start, perf_counter()-fitted


def bank(train, held, seed, outer=False):
    """Return scores, cost and fold diagnostics using only indexed process features."""
    if not train.index.is_unique or not held.index.is_unique or len(train.index.intersection(held.index)):
        raise ValueError("Overlapping or duplicated UID")
    x, y = train[NUMERIC], held[NUMERIC]
    scores, cost, bands, removed = {}, {}, [], []
    start = perf_counter()
    tails = {(col, side): directional_tail(x[col], y[col], side)
             for col in SIDES for side in set([SIDES[col], "two_sided", "upper", "lower"])}
    for i, (a, b) in enumerate([("two_sided", "two_sided"), ("two_sided", "upper"),
                                 ("upper", "upper"), ("two_sided", "lower")]):
        scores[f"T{i}"] = np.maximum(tails[TORQUE,a], tails[LOAD,b])
    scores["M0"] = _robust_score(x, y, "tail")
    for code, features in EXTRA.items():
        for rule in ("max", "wmax", "top2", "mean"):
            scores[f"{code}:{rule}"] = combine([scores["M0"], *[tails[f,SIDES[f]] for f in features]], rule)
    for col in SIDES:
        scores["signal:"+col] = tails[col,SIDES[col]]
    cost.update({name: perf_counter()-start for name in scores})
    for col in [*D4, POWER, DIFF]:
        start = perf_counter()
        scores["K0:"+col] = score_component("empirical_tail", x[[col]], y[[col]])[0]
        cost["K0:"+col] = perf_counter()-start
    for rule, scale in BANDS:
        tag = f"{rule}:{scale}"
        results = {}
        for col in [*D4, POWER, DIFF]:
            start = perf_counter()
            values = x[col].to_numpy()
            factor = 1 if rule == "Scott" else (4/3)**.2
            h = max(values.std(ddof=1), 1e-10)*factor*len(x)**(-.2)*scale
            results[col] = kde(values, y[col], h, SIDES[col])
            elapsed = perf_counter()-start
            for j, score in enumerate(results[col], 1):
                name = f"K{j}:{col}:{tag}"
                scores[name], cost[name] = score, elapsed
            bands.append(dict(feature=col, bandwidth=tag, h=h, unique_train=len(np.unique(values)),
                              train_rows=len(x), mass_below_zero=ndtr(-values/h).mean(),
                              bandwidth_over_iqr=h/max(np.ptp(np.quantile(values,[.25,.75])),1e-10)))
        for j in (2, 3):
            name = f"K{j}:D4:{tag}"
            scores[name] = np.maximum(*(results[c][j-1] for c in D4))
            cost[name] = sum(cost[f"K{j}:{c}:{tag}"] for c in D4)
        if rule == "Scott":  # identical factors for d=2
            start = perf_counter()
            width = x[D4].std().to_numpy()*len(x)**(-1/6)*scale
            name = f"K1:D4:{tag}"
            scores[name] = _joint(x, y, width)
            cost[name] = perf_counter()-start
            bands.append(dict(feature="D4", bandwidth=tag, h=width[0], h_load=width[1], train_rows=len(x)))
    for model in ("tail","svm"):
        start = perf_counter()
        initial = exclusions(x, model, seed)
        overhead = perf_counter()-start
        for i, rate in enumerate(RATES):
            name = f"R{i}:{model}"
            start = perf_counter()
            drop = mask(x.index, initial, rate)
            retained = x.loc[~drop]
            scores[name] = scores["M0"] if name == "R0:tail" else _robust_score(retained, y, model)
            cost[name] = (overhead if rate else 0) + perf_counter()-start
            if outer:
                removed.append(train.loc[drop, ["UID","Type",*NUMERIC]].assign(model=name, initial=initial[drop]))
                for col in NUMERIC:
                    bands.append(dict(model=name, feature=col, train_rows=len(retained), before=len(x),
                                      mean=retained[col].mean(), std=retained[col].std(),
                                      minimum=retained[col].min(), maximum=retained[col].max(),
                                      excluded_min=x.loc[drop,col].min(), excluded_max=x.loc[drop,col].max()))
    return scores, cost, bands, removed