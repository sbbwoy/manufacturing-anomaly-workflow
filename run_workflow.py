"""Run frozen One-Class SVM inference on a new process CSV."""
import argparse
import csv
import hashlib
import json
import logging
import sys
from collections import Counter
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
REQUIRED_COLUMNS = IDS + BASE_FEATURES
MISSING_DEFINITION = "Empty, whitespace-only or CSV NA cells / cells in present, unique required columns"
RANGE_DEFINITION = "Finite numeric cells outside a configured range / finite numeric cells with a configured range"
CANDIDATE_DEFINITION = "Observations scoring at or above the frozen threshold / scored observations"


def _allowed(path):
    path = Path(path).resolve()
    if path == ROOT / "data/ai4i2020.csv" or (path.is_relative_to(ROOT / "artifacts") and any(
        part.lower().startswith(("test_", "final_holdout")) or part.lower() == "split_manifest.csv"
        for part in path.relative_to(ROOT / "artifacts").parts
    )):
        raise ValueError(f"Restricted data path: {path}")
    return path


def _read_input(path, quality):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        try:
            header = next(reader, [])
            occurrences = Counter(header)
            quality["missing_columns"] = sorted(set(REQUIRED_COLUMNS) - set(header))
            quality["duplicate_columns"] = sorted(c for c, count in occurrences.items() if count > 1)
            if any(char in field for field in header for char in "\r\n\0"):
                raise ValueError("Invalid single-line CSV header")
            for row in reader:
                if len(row) != len(header) or any(char in field for field in row for char in "\r\n\0"):
                    raise ValueError(f"Invalid single-line CSV observation at line {reader.line_num}")
        except csv.Error as exc:
            raise ValueError(f"Malformed CSV at line {reader.line_num}: {exc}") from exc
        stream.seek(0)
        frame = (pd.read_csv(stream, dtype={"Product ID": "string"}, skip_blank_lines=False)
                 if header else pd.DataFrame())
    counts = {}
    for column in REQUIRED_COLUMNS:
        if occurrences[column] == 1:
            values = frame[column]
            counts[column] = int((values.isna() | values.astype("string").str.strip().eq("")).sum())
    denominator = len(frame) * len(counts)
    missing = sum(counts.values())
    quality.update(
        rows=len(frame),
        missing_cells_by_column=counts,
        missing_rate=dict(definition=MISSING_DEFINITION, numerator=missing, denominator=denominator,
                          value=missing / denominator if denominator else None,
                          status="evaluated" if denominator else "not_evaluated"),
    )
    if quality["duplicate_columns"] or quality["missing_columns"]:
        raise ValueError("Duplicate or missing required CSV columns")
    uid = frame["UID"]
    if (frame.empty or not pd.api.types.is_integer_dtype(uid) or uid.le(0).any()
            or uid.duplicated().any() or frame["Product ID"].fillna("").str.strip().eq("").any()):
        raise ValueError("Expected observations with unique positive integer UID and Product ID")
    if any(not pd.api.types.is_integer_dtype(frame[c]) for c in ("source_row", "csv_row") if c in frame):
        raise ValueError("Invalid source_row/csv_row mapping")
    if "source_row" not in frame:
        frame["source_row"] = frame["csv_row"] - 2 if "csv_row" in frame else np.arange(len(frame))
    if "csv_row" not in frame:
        frame["csv_row"] = frame.source_row + 2
    if (frame.source_row.lt(0).any() or frame.source_row.duplicated().any()
            or frame.csv_row.lt(2).any() or not frame.source_row.eq(frame.csv_row - 2).all()):
        raise ValueError("Invalid source_row/csv_row mapping")
    return frame


def _verify_hash(key, actual, settings, integrity):
    expected = settings.get(f"{key}_sha256")
    matches = actual == expected
    integrity[key] = dict(status="verified" if matches else "failed", expected=expected, actual=actual)
    if not matches:
        raise ValueError(f"Incompatible {key} hash")


def _load(config, integrity=None):
    if integrity is None:
        integrity = {}
    settings = json.loads(config.read_text(encoding="utf-8-sig"))
    name = settings["model"]
    if name != "one_class_svm" or settings["validation_quantile"] != 0.95:
        raise ValueError("Expected One-Class SVM and validation quantile 0.95")
    hashes = {}
    source = _allowed(config.parent / settings["threshold_source"])
    payload = source.read_bytes()
    hashes["threshold_source"] = hashlib.sha256(payload).hexdigest()
    _verify_hash("threshold_source", hashes["threshold_source"], settings, integrity)
    saved = json.loads(payload.decode("utf-8-sig"))
    threshold = saved["thresholds"][name]
    if (saved["quantile"] != 0.95 or type(threshold) not in (int, float)
            or not np.isfinite(threshold)):
        raise ValueError("Invalid saved validation threshold")
    objects = {}
    for key in ("model", "preprocessor"):
        path = _allowed(config.parent / settings[f"{key}_path"])
        hashes[key] = _sha256(path)
        _verify_hash(key, hashes[key], settings, integrity)
        objects[key] = joblib.load(path)
    pipeline, model = objects["preprocessor"], objects["model"]
    if (not isinstance(model, OneClassSVM) or model.n_features_in_ != len(FEATURES)
            or list(pipeline.named_steps["columns"].get_feature_names_out()) != FEATURES):
        raise ValueError("Incompatible frozen model or feature schema")
    return pipeline, model, threshold, settings, hashes


def _save(stage, frame, scores, threshold, summary, start):
    pred = frame[IDS + ["source_row", "csv_row"]].copy()
    pred["anomaly_score"] = scores
    mask = scores >= threshold
    pred["is_candidate"] = mask
    pred.to_csv(stage / "predictions.csv", index=False)
    pred.join(frame[BASE_FEATURES]).loc[mask].sort_values(
        ["anomaly_score", "UID"], ascending=[False, True]).to_csv(stage / "candidates.csv", index=False)
    summary.update(rows=len(frame), candidates=int(mask.sum()), candidate_fraction=float(mask.mean()))
    summary["candidate_rate"] = dict(definition=CANDIDATE_DEFINITION, numerator=summary["candidates"],
                                     denominator=len(frame), value=summary["candidate_fraction"])
    fig, ax = plt.subplots()
    ax.hist(scores, bins=30)
    ax.axvline(threshold, color="red", label="Validation 95th percentile")
    ax.set(xlabel="One-Class SVM anomaly score", ylabel="Observations")
    ax.legend()
    fig.savefig(stage / "scores.png", bbox_inches="tight")
    plt.close(fig)
    plot_process_distributions(frame, np.where(mask, "candidate", "reference"), stage / "process.png")
    lines = ["# 공정 이상 후보 검토", "", f"Validation 95분위수 임계값은 {threshold:.8g}이다.", ""]
    missing = summary["input_quality"]["missing_rate"]
    summary["elapsed_seconds"] = perf_counter() - start
    lines += [
        f"- 결측률 — {missing['value']:.2%} ({missing['numerator']}/{missing['denominator']}). "
        "필수 열의 전체 셀 중 빈 값·공백·CSV NA 셀의 비율이다.",
        "- 범위 이탈률 — 미평가. 범위가 정의된 열의 유한 수치 셀 중 해당 범위를 벗어난 "
        "셀의 비율이며, 정의된 범위가 없어 분모는 0이다.",
        f"- 후보 비율 — {mask.mean():.2%} ({mask.sum()}/{len(frame)}). 점수를 산출한 전체 관측 중 "
        "고정 임계값 이상인 관측의 비율이다.",
        "- SHA-256 검증 통과 — 모델, 전처리기, 임계값 출처. 입력과 설정 파일은 추론 전후 해시가 일치했다.",
        f"- 실행 시간 — {summary['elapsed_seconds']:.3f}초 (시작부터 결과 요약 작성 직전까지).",
        "",
    ]
    for label, subset in [("후보", frame.loc[mask]), ("기준 미만", frame.loc[~mask])]:
        values = ", ".join(f"{c} {subset[c].median():.2f}" for c in PROCESS) if len(subset) else "관측 없음"
        lines.append(f"- {label} 공정값 중앙값 — {values}")
    lines += ["", "점수는 학습 분포에서 벗어난 정도를 나타낸다. 고장 확률은 산출하지 않는다. "
              "집단 간 변수 차이만으로 원인을 확정할 수 없으며, 임계값은 검토용이다."]
    (stage / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (stage / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def run(input_path, output, config=DEFAULT_CONFIG):
    """Infer from a CSV and frozen config, publish a new directory, and return its summary.

    Invalid input, bundle or output paths raise an exception and log available diagnostics.
    """
    output = Path(output).absolute()
    start = perf_counter()
    log = logging.Logger("workflow")
    history = ""
    safe_parent = False
    quality = dict(
        missing_rate=dict(definition=MISSING_DEFINITION, numerator=None, denominator=None,
                          value=None, status="not_evaluated"),
        out_of_range_rate=dict(definition=RANGE_DEFINITION, numerator=None, denominator=0,
                               value=None, status="not_evaluated", reason="No QA ranges configured"),
    )
    integrity = {key: {"status": "not_checked"} for key in ("threshold_source", "model", "preprocessor")}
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
                path = _allowed(input_path)
                input_hash = _sha256(path)
                frame = _read_input(path, quality)
                config = _allowed(config)
                config_hash = _sha256(config)
                log.info("Input schema and identifiers validated")
                pipeline, model, threshold, settings, hashes = _load(config, integrity)
                features = pipeline.transform(frame[BASE_FEATURES])
                if not np.isfinite(features).all():
                    raise ValueError("Nonfinite transformed features")
                log.info("Process quality validated and features transformed")
                scores = _score_model(settings["model"], model, features)
                log.info("Scores calculated and frozen threshold loaded")
                if input_hash != _sha256(path) or config_hash != _sha256(config):
                    raise ValueError("Input or configuration changed during inference")
                hashes.update(input=input_hash, config=config_hash)
                summary = dict(model=settings["model"], threshold=threshold, settings=settings, sha256=hashes,
                               input_quality=quality, integrity=integrity)
                _save(stage, frame, scores, threshold, summary, start)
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
            try:
                with NamedTemporaryFile(dir=output.parent, prefix=output.name+".failed.", suffix=".log",
                                        mode="w", encoding="utf-8", delete=False) as failure:
                    failure.write(history + message + "\n")
                    failure.write("Input quality: " + json.dumps(quality) + "\n")
                    failure.write("Integrity: " + json.dumps(integrity) + "\n")
            except OSError as log_error:
                print(f"Could not write failure log: {log_error}", file=sys.stderr)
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
