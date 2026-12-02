"""Run frozen One-Class SVM inference on a new process CSV."""
import argparse
import csv
import json
import logging
import sys
from pathlib import Path
from tempfile import TemporaryDirectory, NamedTemporaryFile
from time import perf_counter

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.svm import OneClassSVM

from analyze_candidates import plot_process_distributions
from compare_unsupervised import _score_model, _sha256
from eda import IDS, PROCESS
from preprocess import BASE_FEATURES
from train_models import FEATURES

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "config/workflow.json"


def _allowed(path):
    path = Path(path).resolve()
    if path == ROOT / "data/ai4i2020.csv" or (path.is_relative_to(ROOT / "artifacts") and any(
        part.lower().startswith(("test_", "final_holdout")) or part.lower() == "split_manifest.csv"
        for part in path.relative_to(ROOT / "artifacts").parts
    )):
        raise ValueError(f"Restricted data path: {path}")
    return path


def _read_input(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, [])
        for row in reader:
            if len(row) != len(header) or any("\n" in field or "\r" in field for field in row):
                raise ValueError(f"Invalid single-line CSV observation at line {reader.line_num}")
    if len(set(header)) != len(header) or set(IDS + BASE_FEATURES) - set(header):
        raise ValueError("Duplicate or missing required CSV columns")
    frame = pd.read_csv(path, dtype={"Product ID": "string"}, skip_blank_lines=False)
    uid = frame["UID"]
    if (frame.empty or not pd.api.types.is_integer_dtype(uid) or uid.le(0).any()
            or uid.duplicated().any() or frame["Product ID"].fillna("").str.strip().eq("").any()):
        raise ValueError("Expected observations with unique positive integer UID and Product ID")
    if "source_row" not in frame:
        frame["source_row"] = frame["csv_row"] - 2 if "csv_row" in frame else np.arange(len(frame))
    if "csv_row" not in frame:
        frame["csv_row"] = frame.source_row + 2
    if (not all(pd.api.types.is_integer_dtype(frame[c]) for c in ["source_row", "csv_row"])
            or frame.source_row.lt(0).any() or frame.source_row.duplicated().any()
            or not frame.csv_row.eq(frame.source_row + 2).all()):
        raise ValueError("Invalid source_row/csv_row mapping")
    return frame


def _load(config):
    settings = json.loads(config.read_text(encoding="utf-8-sig"))
    name = settings["model"]
    if name != "one_class_svm" or settings["validation_quantile"] != 0.95:
        raise ValueError("Expected One-Class SVM and validation quantile 0.95")
    hashes = {}
    objects = {}
    for key in ("model", "preprocessor"):
        path = _allowed(config.parent / settings[f"{key}_path"])
        hashes[key] = _sha256(path)
        if hashes[key] != settings[f"{key}_sha256"]:
            raise ValueError(f"Incompatible {key} hash")
        objects[key] = joblib.load(path)
    pipeline, model = objects["preprocessor"], objects["model"]
    if (not isinstance(model, OneClassSVM) or model.n_features_in_ != len(FEATURES)
            or list(pipeline.named_steps["columns"].get_feature_names_out()) != FEATURES):
        raise ValueError("Incompatible frozen model or feature schema")
    source = _allowed(config.parent / settings["threshold_source"])
    saved = json.loads(source.read_text(encoding="utf-8-sig"))
    threshold = saved["thresholds"][name]
    if (saved["quantile"] != 0.95 or type(threshold) not in (int, float)
            or not np.isfinite(threshold)):
        raise ValueError("Invalid saved validation threshold")
    hashes["threshold_source"] = _sha256(source)
    return pipeline, model, threshold, settings, hashes


def _save(stage, frame, scores, threshold, summary):
    pred = frame[IDS + ["source_row", "csv_row"]].copy()
    pred["anomaly_score"] = scores
    mask = scores >= threshold
    pred["is_candidate"] = mask
    pred.to_csv(stage / "predictions.csv", index=False)
    pred.join(frame[BASE_FEATURES]).loc[mask].sort_values(
        ["anomaly_score", "UID"], ascending=[False, True]).to_csv(stage / "candidates.csv", index=False)
    summary.update(rows=len(frame), candidates=int(mask.sum()), candidate_fraction=float(mask.mean()))
    (stage / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    fig, ax = plt.subplots()
    ax.hist(scores, bins=30)
    ax.axvline(threshold, color="red", label="Validation 95th percentile")
    ax.set(xlabel="One-Class SVM anomaly score", ylabel="Observations")
    ax.legend()
    fig.savefig(stage / "scores.png", bbox_inches="tight")
    plt.close(fig)
    plot_process_distributions(frame, np.where(mask, "candidate", "reference"), stage / "process.png")
    lines = ["# 공정 이상 후보 검토", "", f"{len(frame)}건 중 {mask.sum()}건 ({mask.mean():.1%})이 "
             f"Validation 임계값 {threshold:.8g} 이상이다.", ""]
    for label, subset in [("후보", frame.loc[mask]), ("기준 미만", frame.loc[~mask])]:
        values = ", ".join(f"{c} {subset[c].median():.2f}" for c in PROCESS) if len(subset) else "관측 없음"
        lines.append(f"- {label} 공정값 중앙값 — {values}")
    lines += ["", "점수는 학습 분포에서 벗어난 정도를 나타낸다. 고장 확률은 산출하지 않는다. "
              "집단 간 변수 차이만으로 원인을 확정할 수 없으며, 임계값은 검토용이다."]
    (stage / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(input_path, output, config=DEFAULT_CONFIG):
    """Publish a new inference directory and return its summary. Invalid runs raise and log."""
    output = Path(output).absolute()
    start = perf_counter()
    log = logging.Logger("workflow")
    history = ""
    safe_parent = False
    try:
        _allowed(output)
        safe_parent = True
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as temp:
            stage = Path(temp) / "results"
            stage.mkdir()
            handler = logging.FileHandler(stage / "run.log", encoding="utf-8")
            handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
            log.addHandler(handler)
            try:
                if output.exists() or output.is_symlink():
                    raise FileExistsError(output)
                path, config = _allowed(input_path), _allowed(config)
                input_hash = _sha256(path)
                config_hash = _sha256(config)
                frame = _read_input(path)
                log.info("Input schema and identifiers validated")
                pipeline, model, threshold, settings, hashes = _load(config)
                features = pipeline.transform(frame[BASE_FEATURES])
                if not np.isfinite(features).all():
                    raise ValueError("Nonfinite transformed features")
                log.info("Process quality validated and features transformed")
                scores = _score_model(settings["model"], model, features)
                log.info("Scores calculated and frozen threshold loaded")
                if input_hash != _sha256(path) or config_hash != _sha256(config):
                    raise ValueError("Input or configuration changed during inference")
                hashes.update(input=input_hash, config=config_hash)
                summary = dict(model=settings["model"], threshold=threshold, settings=settings, sha256=hashes)
                _save(stage, frame, scores, threshold, summary)
                log.info("Saved report, plots and tables for %d candidates in %.3fs",
                         summary["candidates"], perf_counter() - start)
            finally:
                handler.close()
                log.removeHandler(handler)
                history = (stage / "run.log").read_text(encoding="utf-8")
            if output.exists() or output.is_symlink():
                raise FileExistsError(output)
            stage.rename(output)
            return summary
    except Exception as exc:
        message = f"Failed after {perf_counter()-start:.3f}s: {type(exc).__name__}: {exc}"
        print(message, file=sys.stderr)
        if safe_parent and output.parent.is_dir():
            with NamedTemporaryFile(dir=output.parent, prefix=output.name+".failed.", suffix=".log",
                                    mode="w", encoding="utf-8", delete=False) as failure:
                failure.write(history + message + "\n")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    try:
        run(args.input, args.output, args.config)
    except Exception:
        sys.exit(1)
