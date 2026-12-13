"""Training-only OCSVM scoring and calibration for EXP-012."""
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.svm import OneClassSVM

from experiment_domain_models import BASE_PARAMETERS, DOMAINS
from experiment_threshold_ensemble_core import calibrated_rank, cutoff, top_mask
from preprocess import NUMERIC

FEATURES = {**DOMAINS, "G0": tuple(NUMERIC)}
FULL = ("Q0", "Q1", "Q3", "Q4")
SPLIT = ("Q2", "Q1_split", "Q4_split")
METHODS = (*FULL, *SPLIT)
INTEGRATIONS = ("G1", "G2", "G3", "G4")
NU_GRID = (0.01, 0.03, 0.05, 0.1)
GAMMA_GRID = (0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, "scale")
BUDGETS = (0.01, 0.03, 0.05, 0.10)
BUDGET = 0.05
MARGIN = 0.001


@dataclass
class DomainFit:
    """An unweighted RBF OCSVM and its fitted numeric scaler."""
    model: OneClassSVM
    scaler: StandardScaler
    domain: str
    n: int
    fit_seconds: float

    @property
    def dual_sum(self):
        return float(np.sum(self.model.dual_coef_))

    def metadata(self):
        """Return audited libsvm scale, boundary, and support-vector quantities."""
        s = len(self.model.support_)
        return {"n_train": self.n, "nu": self.model.nu, "gamma": self.model.gamma,
                "actual_gamma": float(self.model._gamma), "offset": float(self.model.offset_[0]),
                "intercept": float(self.model.intercept_[0]), "dual_sum": self.dual_sum,
                "nu_n_train": self.model.nu * self.n, "support_count": s, "support_rate": s / self.n,
                "fit_seconds": self.fit_seconds}

    def matrix(self, features):
        return self.scaler.transform(np.asarray(features[list(FEATURES[self.domain])], dtype=float))

    def decision(self, features):
        """Return the actual signed margin for process-feature rows."""
        return self.model.decision_function(self.matrix(features))

    def audit_scores(self, features):
        """Check score_samples, decision_function, and the actual libsvm offset."""
        x = self.matrix(features)
        decision = self.model.decision_function(x)
        samples = self.model.score_samples(x)
        error = float(np.max(np.abs(samples - (decision + self.model.offset_[0]))))
        if error > 1e-10 or not np.isclose(self.model.offset_[0], -self.model.intercept_[0]):
            raise ValueError("OCSVM score_samples and offset disagree")
        return decision, samples, error


def fit_standardized(domain, scaler, matrix, nu, gamma, prep_seconds=0.0):
    """Fit from numeric rows with unit sample weights and verify the scale identity."""
    start = perf_counter()
    model = OneClassSVM(kernel="rbf", nu=nu, gamma=gamma).fit(matrix)
    fit = DomainFit(model, scaler, domain, len(matrix), perf_counter() - start + prep_seconds)
    if model.fit_status_ != 0 or not np.isclose(fit.dual_sum, nu * fit.n, rtol=1e-10, atol=1e-12):
        raise ValueError(f"{domain}: OCSVM did not satisfy the unweighted dual-scale identity")
    return fit


def fit_domain(train, domain, params=BASE_PARAMETERS):
    """Fit using the eight process columns only; Type and labels are excluded."""
    if list(train.columns) != NUMERIC or not len(train):
        raise ValueError("Only the eight process features may reach the OCSVM fit")
    start = perf_counter()
    scaler = StandardScaler()
    matrix = scaler.fit_transform(np.asarray(train[list(FEATURES[domain])], dtype=float))
    return fit_standardized(domain, scaler, matrix, params["nu"], params["gamma"],
                            perf_counter() - start)


def bank(train, evaluate, settings, names=tuple(FEATURES)):
    """Return aligned anomaly score, scale-normalized score, and fit details."""
    raw, normalized, fits, elapsed = {}, {}, {}, {}
    for domain in names:
        fit = fit_domain(train, domain, settings.get(domain, BASE_PARAMETERS))
        start = perf_counter()
        raw[domain] = -fit.decision(evaluate)
        normalized[domain] = raw[domain] / fit.dual_sum
        elapsed[domain] = perf_counter() - start
        fits[domain] = fit
    return pd.DataFrame(raw, index=evaluate.index), pd.DataFrame(normalized, index=evaluate.index), fits, elapsed


def transform(method, reference, scores):
    """Fit a transform on the reference alone, then map the supplied scores."""
    ref = np.asarray(reference, dtype=float)
    values = np.asarray(scores, dtype=float)
    if not ref.size or not np.isfinite(ref).all() or not np.isfinite(values).all():
        raise ValueError("Calibration requires finite reference and scored vectors")
    if method in {"Q0", "Q2", "Q3"}:
        return calibrated_rank(ref, values)
    if method.startswith("Q1"):
        prep = QuantileTransformer(n_quantiles=min(len(ref), 1000), subsample=None,
                                   output_distribution="uniform")
        return prep.fit(ref[:, None]).transform(values[:, None]).ravel()
    if method.startswith("Q4"):
        median = np.median(ref)
        spread = 1.4826 * np.median(np.abs(ref - median))
        if spread == 0:
            spread = ref.std() if np.ptp(ref) else 0.0
        return (values - median) / spread if spread else np.sign(values - median)
    raise ValueError(f"Unknown calibration method: {method}")


def transform_bank(method, reference, scores):
    """Apply the same named strategy separately to each fitted domain's scores."""
    return pd.DataFrame({name: transform(method, reference[name], scores[name])
                         for name in scores}, index=scores.index)


def tail_stats(values, prefix=""):
    """Return moments, quantiles and ties for a nonempty finite score vector."""
    x = np.asarray(values, dtype=float)
    if not x.size:
        return {}
    q = np.quantile(x, [.01, .05, .25, .50, .75, .95, .99])
    unique, counts = np.unique(x, return_counts=True)
    return {**{prefix + name: float(value) for name, value in
               (("min", x.min()), ("max", x.max()), ("mean", x.mean()),
                ("std", x.std()), ("median", q[3]))},
            **{f"{prefix}p{i:02d}": float(v) for i, v in zip((1, 5, 25, 50, 75, 95, 99), q)},
            prefix + "unique_values": len(unique),
            prefix + "tie_rate": float(counts[counts > 1].sum() / len(x))}


def endpoints(reference, scores, mapped):
    """Measure support extrapolation separately from exact endpoint ties."""
    x, r, m = np.asarray(scores), np.asarray(reference), np.asarray(mapped)
    return {"below_reference": float(np.mean(x < r.min())), "above_reference": float(np.mean(x > r.max())),
            "equals_reference_min": float(np.mean(x == r.min())),
            "equals_reference_max": float(np.mean(x == r.max())),
            "mapped_zero": float(np.mean(m == 0)), "mapped_one": float(np.mean(m == 1))}


def signature(index):
    return sha256(np.asarray(sorted(index), dtype="<i8").tobytes()).hexdigest()


def rank_correlation(a, b):
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(spearmanr(a, b).statistic)


def mask(uid, scores, budget=BUDGET):
    return top_mask(uid, scores, budget)


def fixed_rate(ref_scores, scored, budget):
    threshold = cutoff(ref_scores, budget)
    return threshold, float(np.mean(np.asarray(scored) >= threshold))
