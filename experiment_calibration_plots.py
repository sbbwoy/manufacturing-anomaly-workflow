"""Scientific plots of score concentration, domain boundaries, and calibration."""
import json

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.ndimage import label

import experiment_calibration_models as cal
from experiment_domain_models import DOMAINS
from preprocess import DERIVED, PROCESS

COLORS = ("#28577e", "#c05b35")
SHORT = {PROCESS[0]: "Air temp. (K)", PROCESS[2]: "Speed (rpm)", PROCESS[3]: "Torque (Nm)",
         PROCESS[4]: "Wear (min)", DERIVED[0]: "Temperature difference (K)",
         DERIVED[1]: "Power (W)", DERIVED[2]: "Torque × wear (Nm min)"}


def _save(fig, path):
    try:
        fig.savefig(path, dpi=155)
    finally:
        plt.close(fig)


def _bounds_plot(features, tuned, path):
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 8), layout="constrained")
    geometry = []
    for domain, ax in zip(DOMAINS, axes.flat):
        columns = list(DOMAINS[domain])
        one = len(columns) == 1
        first, second = ((PROCESS[0], DERIVED[0]) if domain == "D1"
                         else (columns[0], columns[-1]))
        x = np.linspace(*features[first].quantile([.005, .995]), 180 if one else 100)
        if one:
            grid = pd.DataFrame({first: x})
        else:
            y = np.linspace(*features[second].quantile([.005, .995]), 100)
            xx, yy = np.meshgrid(x, y)
            grid = pd.DataFrame({first: xx.ravel(), second: yy.ravel()})
            if domain == "D1":
                grid[PROCESS[1]] = grid[first] + grid[second]
                grid[PROCESS[2]] = features[PROCESS[2]].median()
        fits = [cal.fit_domain(features, domain)]
        fits.append(fits[0] if tuned[domain] == cal.BASE_PARAMETERS else cal.fit_domain(features, domain, tuned[domain]))
        for i, (name, fit, color) in enumerate(zip(("baseline", "tuned"), fits, COLORS, strict=True)):
            signed = fit.decision(grid)
            roots = []
            if one:
                ax.plot(x, -signed, color=color, linestyle=("-" if i == 0 else "--"))
                change = np.flatnonzero(np.signbit(signed[:-1]) != np.signbit(signed[1:]))
                for j in change:
                    point = x[j] - signed[j] * (x[j + 1] - x[j]) / (signed[j + 1] - signed[j])
                    roots.append(float(point))
                    ax.axvline(point, color=color, linestyle=":", alpha=.75)
            else:
                if signed.min() < 0 < signed.max():
                    ax.contour(xx, yy, signed.reshape(xx.shape), levels=[0], colors=[color],
                               linestyles=["-" if i == 0 else "--"], linewidths=[1.6])
                if domain != "D1":
                    sv = fit.scaler.inverse_transform(fit.model.support_vectors_)
                    ax.scatter(sv[:, columns.index(first)], sv[:, columns.index(second)],
                               color=color, s=5, alpha=.22)
            stable_meta = {k: v for k, v in fit.metadata().items() if k != "fit_seconds"}
            geometry.append({"seed": 42, "fold": 1, "domain": domain, "profile": name + "_visual_grid",
                             **stable_meta, "grid_points": len(grid),
                             "grid_fraction_outside": float(np.mean(signed < 0)),
                             "axis_x": first, "axis_y": "" if one else second,
                             "crossings_1d_approx": json.dumps(roots),
                             "slice_fixed_speed": features[PROCESS[2]].median() if domain == "D1" else np.nan})
        # Characterize every prescribed setting on the same representative slice.
        mesh = grid if one else grid.iloc[np.arange(len(grid)).reshape(xx.shape)[::4, ::4].ravel()]
        grid_shape = (len(mesh),) if one else xx[::4, ::4].shape
        scaler = fits[0].scaler
        training = fits[0].matrix(features)
        projected = fits[0].matrix(mesh)
        for nu, gamma in ((n, g) for n in cal.NU_GRID for g in cal.GAMMA_GRID):
            setup = {"nu": nu, "gamma": gamma}
            reusable = next((fit for fit in fits
                             if fit.model.nu == setup["nu"] and fit.model.gamma == setup["gamma"]), None)
            fit = reusable or cal.fit_standardized(domain, scaler, training, nu, gamma)
            outside = (fit.model.decision_function(projected) < 0).reshape(grid_shape)
            transitions = int(sum(np.count_nonzero(np.diff(outside, axis=d)) for d in range(outside.ndim)))
            geometry.append({"seed": 42, "fold": 1, "domain": domain, "profile": "grid_visual_slice",
                             **{k: v for k, v in fit.metadata().items() if k != "fit_seconds"},
                             "grid_points": outside.size, "grid_fraction_outside": float(outside.mean()),
                             "grid_sign_transitions": transitions,
                             "grid_outside_components": int(label(outside)[1]),
                             "axis_x": first, "axis_y": "" if one else second,
                             "slice_fixed_speed": features[PROCESS[2]].median() if domain == "D1" else np.nan})
        ax.set_xlabel(SHORT[first])
        if one:
            ax.axhline(0, color="#808890", linewidth=.8)
            ax.set_ylabel("Anomaly score (−decision)")
        else:
            ax.set_ylabel(SHORT[second])
        title = f"{domain} · conditional slice, fixed speed" if domain == "D1" else domain
        ax.set_title(title)
    legend_axis = axes.flat[-1]
    legend_axis.axis("off")
    legend_axis.legend(handles=[Line2D([0], [0], color=COLORS[0], label="Frozen parameters"),
                                Line2D([0], [0], color=COLORS[1], linestyle="--", label="Inner-selected parameters"),
                                Line2D([0], [0], color="#68717b", linestyle=":", label="1D boundary crossing"),
                                Line2D([0], [0], color="#68717b", marker=".", linestyle="", label="D4/D5 training support vectors")],
                       loc="center", frameon=False)
    fig.suptitle("Seed 42, fold 1 · outer training only")
    _save(fig, path)
    return geometry


def write_plots(tables, stage, representative):
    """Write three diagnostic figures and return representative boundary metadata."""
    fit, params = representative
    geometry = _bounds_plot(fit, params, stage / "decision_boundaries.png")
    scores = tables["oof_scores"]
    diag = tables["score_scale_diagnostics"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    colors = ("#245c82", "#008578", "#84549b", "#c05b35", "#8b7238")
    for d, color in zip(DOMAINS, colors):
        left.hist(scores["q0_" + d], bins=np.linspace(0, 1, 31), density=True, histtype="step",
                  linewidth=1.4, label=d, color=color)
    left.set(xlabel="Outer Q0 percentile", ylabel="Density", title="Outer diagnostic score pile-up")
    left.legend(frameon=False, fontsize=8)
    current = diag.loc[diag["size"].eq("full")]
    end = current.groupby(["domain", "reference_regime"]).mapped_zero.mean().unstack().loc[list(DOMAINS)]
    pos = np.arange(len(end))
    right.bar(pos - .17, end["half_size_reference"], .34, color=COLORS[1], label="Half-size model reference")
    right.bar(pos + .17, end["matched"], .34, color=COLORS[0], label="Same-model reference")
    right.set(xticks=pos, xticklabels=end.index, ylim=(0, 1), ylabel="Share mapped to zero",
              title="Controlled, common unseen rows")
    right.legend(frameon=False, fontsize=8)
    _save(fig, stage / "score_distribution.png")

    metrics = tables["calibration_metrics"]
    comparison = metrics.loc[metrics.component.eq("G3") & metrics.budget.eq(.05)]
    ap = comparison.groupby("calibration").ap.agg(["mean", "std"]).loc[list(cal.METHODS)]
    endpoint = (metrics.loc[metrics.component.isin(DOMAINS) & metrics.budget.eq(.05)]
                .groupby("calibration").mapped_zero.mean().loc[list(cal.METHODS)])
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    places = np.arange(len(ap))
    left.errorbar(ap["mean"], places, xerr=ap["std"], fmt="o", capsize=3, color=COLORS[0])
    left.set(yticks=places, yticklabels=ap.index, xlabel="G3 AP (fold mean ± SD)", title="Frozen-parameter calibration")
    left.invert_yaxis()
    right.barh(places, endpoint, color=COLORS[1])
    right.set(yticks=places, yticklabels=endpoint.index, xlabel="Domain score fraction exactly zero",
              title="Zero can be a center under Q4")
    right.invert_yaxis()
    for ax in (left, right):
        ax.grid(axis="x", alpha=.25)
        ax.spines[["top", "right"]].set_visible(False)
    _save(fig, stage / "calibration_comparison.png")
    return geometry
