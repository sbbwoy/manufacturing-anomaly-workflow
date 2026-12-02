"""Review saved validation scores in original process units."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from compare_unsupervised import (SCORE_COLUMNS, THRESHOLD_QUANTILE, _load_features,
                                  _load_tracking_metadata, _load_validation_labels, _sha256)
from preprocess import NUMERIC, PROCESS, ProcessFeatures
from train_models import TARGET

ROOT = Path(__file__).resolve().parent / "artifacts"
PRE = ROOT / "preprocessing"
COMP = ROOT / "unsupervised_comparison"
INPUTS = [COMP / "validation_scores.csv", PRE / "validation_features.csv",
          PRE / "validation_tracking.csv", PRE / "preprocessor.joblib",
          COMP / "summary.json", COMP / "metrics.csv"]
SVM = "one_class_svm"


def plot_process_distributions(frame, groups, path):
    """Save process densities by review group; missing process columns raise KeyError."""
    fig, axes = plt.subplots(len(PROCESS), figsize=(8, 2.3*len(PROCESS)), constrained_layout=True)
    try:
        for ax, col in zip(axes, PROCESS):
            bins = np.histogram_bin_edges(frame[col], bins=30)
            for group in ("reference", "candidate"):
                values = frame.loc[groups == group, col]
                if not values.empty:
                    ax.hist(values, bins=bins, density=True, histtype="step", label=group)
            ax.set_xlabel(col)
            ax.set_ylabel("Density")
            ax.legend()
        fig.savefig(path)
    finally:
        plt.close(fig)


def run(output=ROOT / "anomaly_analysis"):
    """Write a new validation review directory. Raise ValueError on inconsistent inputs."""
    output = Path(output).resolve()
    if output.exists() or not output.parent.is_dir():
        raise ValueError("Output must be a new directory under an existing parent")
    scores, features, tracking, pipeline, provenance, metrics = INPUTS
    hashes = {p.name: _sha256(p) for p in INPUTS}
    prior = json.loads(provenance.read_text())["input_sha256"]
    for path in (features, tracking):
        if hashes[path.name] != prior[path.name]:
            raise ValueError(f"Comparison input hash mismatch: {path.name}")
    x = _load_features(features, "validation")
    meta = _load_tracking_metadata(tracking, "validation", len(x))
    frame = pd.read_csv(scores)
    if not frame[meta.columns].equals(meta):
        raise ValueError("Score and feature tracking rows disagree")
    fitted = joblib.load(pipeline).named_steps["columns"]
    raw = fitted.named_transformers_["numeric"].inverse_transform(x.iloc[:, 3:].to_numpy())
    frame[NUMERIC] = raw
    frame["Type"] = x.iloc[:, :3].idxmax(axis=1).str[-1]
    saved = pd.read_csv(metrics).set_index("model")
    flags = pd.DataFrame(index=frame.index)
    thresholds = {}
    for model, col in SCORE_COLUMNS.items():
        if not np.isfinite(frame[col]).all():
            raise ValueError(f"Invalid scores for {model}")
        threshold = float(np.quantile(frame[col], THRESHOLD_QUANTILE))
        flags[model] = frame[col] >= threshold
        if not np.isclose(threshold, saved.at[model, "threshold"]) or flags[model].sum() != saved.at[model, "flagged_rows"]:
            raise ValueError(f"Candidate rule disagrees with comparison for {model}")
        thresholds[model] = threshold
    labels = _load_validation_labels(tracking, len(x))
    if not np.array_equal(frame[TARGET], labels):
        raise ValueError("Validation labels disagree")
    mask = flags[SVM]
    groups = np.where(mask, "candidate", "reference")
    stats = frame.melt(id_vars=["UID"], value_vars=PROCESS, var_name="variable").merge(
        pd.DataFrame({"UID": frame.UID, "group": groups}), on="UID").groupby(["variable", "group"]).value.describe()
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "review"
        stage.mkdir()
        frame[mask].sort_values([SCORE_COLUMNS[SVM], "UID"], ascending=[False, True]).to_csv(stage / "candidates.csv", index=False)
        pd.concat([frame[["UID", "source_row", TARGET]], flags], axis=1).to_csv(stage / "model_candidates.csv", index=False)
        stats.to_csv(stage / "variable_statistics.csv")
        lines = ["# Validation 이상 후보 검토", "", f"{len(frame)}행 중 One-Class SVM 후보 {mask.sum()}건. 후보의 고장 라벨은 {labels[mask].sum()}건이며 전체 고장 라벨은 {labels.sum()}건이다.",
                 "95분위수 이상(동점 포함)은 임시 검토 기준이다. 기준 미만 집단에도 공정 이상이 있을 수 있다.", "", "## 공정값 중앙값 (후보 / 기준 미만)", ""]
        for col in PROCESS:
            lines.append(f"- {col}  {frame.loc[mask,col].median():.2f} / {frame.loc[~mask,col].median():.2f}")
        lines += ["", "## 모델별 검출 차이", ""]
        for model in flags:
            lines.append(f"- {model} 후보 {flags[model].sum()}건, SVM과 공통 {(flags[model] & mask).sum()}건, 단독 {(flags[model] & flags.sum(axis=1).eq(1)).sum()}건")
        lines += ["", "변수 분포는 후보 집단의 연관성을 보여준다. 고장 원인이나 개별 변수 기여도는 확정할 수 없다. 고장 라벨은 선정 후 비교에만 사용했다."]
        (stage / "report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
        columns = list(SCORE_COLUMNS.values())
        fig, axes = plt.subplots(len(columns), figsize=(8, 2.3*len(columns)), constrained_layout=True)
        for ax, col in zip(axes, columns):
            ax.hist(frame[col], bins=30)
            ax.axvline(frame[col].quantile(THRESHOLD_QUANTILE), color="red", label="95th percentile")
            ax.set_xlabel(col)
            ax.legend()
        fig.savefig(stage / "scores.png")
        plt.close(fig)
        plot_process_distributions(frame, groups, stage / "process.png")
        summary = dict(rows=len(frame), input_sha256=hashes, quantile=THRESHOLD_QUANTILE,
                       rule="score >= linear quantile", thresholds=thresholds, counts=flags.sum().to_dict())
        (stage / "summary.json").write_text(json.dumps(summary, indent=2))
        if any(_sha256(p) != hashes[p.name] for p in INPUTS):
            raise ValueError("Input changed during analysis")
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "anomaly_analysis")
    run(parser.parse_args().output)
