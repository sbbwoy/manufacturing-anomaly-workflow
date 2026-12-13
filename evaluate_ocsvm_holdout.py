"""Evaluate the frozen One-Class SVM on the stored AI4I Test split once."""
import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve

from compare_unsupervised import _score_model, _sha256
from evaluate_holdout import check_manifest, update_record
from evaluate_validation import metrics
from run_workflow import _load
from train_models import FEATURES, TARGET, TRACK_COLS, load_split

MODEL = "one_class_svm"
THRESHOLD = 0.052620755474891916
CONFIG = Path(__file__).resolve().parent / "config/ocsvm_final_holdout.json"
TEST_FILES = ("split_manifest.csv", "test_features.csv", "test_tracking.csv")
COMPARISON_METRICS = ("ap", "roc_auc", "precision", "recall", "f1", "f2", "fpr", "candidate_fraction")
SCORE = "one_class_svm_anomaly_score"


def _check_hashes(paths):
    for path, expected in paths.items():
        if _sha256(path) != expected:
            raise ValueError(f"Frozen input hash mismatch: {path.name}")


def _evaluate(labels, scores):
    result = metrics(labels, scores, THRESHOLD)
    result["fpr"] = result["fp"] / (result["fp"] + result["tn"])
    result["candidate_fraction"] = (result["fp"] + result["tp"]) / result["rows"]
    return result


def _save_plots(stage, splits, results):
    fig, ax = plt.subplots()
    for name, (labels, scores) in splits.items():
        precision, recall, thresholds = precision_recall_curve(labels, scores)
        pd.DataFrame({"recall": recall, "precision": precision, "threshold": np.r_[thresholds, np.nan]}
                     ).to_csv(stage / f"{name.lower()}_pr_curve.csv", index=False)
        result = results[name]
        ax.step(recall, precision, where="post", label=f"{name} (AP={result['ap']:.3f})")
        ax.scatter(result["recall"], result["precision"], marker="o")
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02),
           title="One-Class SVM precision–recall")
    ax.legend()
    fig.savefig(stage / "pr_curve.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    test = results["Test"]
    matrix = [[test["tn"], test["fp"]], [test["fn"], test["tp"]]]
    pd.DataFrame(matrix, index=["label_0", "label_1"], columns=["below_threshold", "candidate"]
                 ).to_csv(stage / "confusion_matrix.csv")
    display = ConfusionMatrixDisplay(np.asarray(matrix))
    display.plot(cmap="Blues", colorbar=False)
    display.ax_.set(xlabel="Predicted candidate", ylabel="Machine failure label", title="Test confusion matrix")
    display.ax_.set_xticks([0, 1], labels=["Below threshold", "Candidate"])
    display.ax_.set_yticks([0, 1], labels=["Label 0", "Label 1"])
    display.figure_.savefig(stage / "confusion_matrix.png", dpi=160, bbox_inches="tight")
    plt.close(display.figure_)


def _write_results(stage, predictions, splits, summary):
    results = summary["metrics"]
    validation, test = results["Validation"], results["Test"]
    errors = predictions.loc[predictions[TARGET].ne(predictions["is_candidate"])].copy()
    errors["error_type"] = np.where(errors[TARGET].eq(1), "FN", "FP")
    errors["threshold_margin"] = errors[SCORE] - THRESHOLD
    predictions.to_csv(stage / "test_predictions.csv", index=False)
    errors.to_csv(stage / "test_errors.csv", index=False)
    pd.DataFrame([{"split": name, **result} for name, result in results.items()]
                 ).to_csv(stage / "metrics.csv", index=False)
    _save_plots(stage, splits, results)

    names = ("AP", "ROC-AUC", "Precision", "Recall", "F1", "F2", "FPR", "후보 비율")
    table = ["| 지표 | Validation | Test | 차이 (Test − Validation) |", "|---|---:|---:|---:|"]
    for label, key in zip(names, COMPARISON_METRICS):
        table.append(f"| {label} | {validation[key]:.6f} | {test[key]:.6f} | {summary['test_minus_validation'][key]:+.6f} |")

    error_rows = []
    for kind, cases in errors.groupby("error_type", sort=False):
        nearest = cases.loc[cases.threshold_margin.abs().nsmallest(5).index, "UID"]
        error_rows.append(f"- {kind} {len(cases)}건, 이상 점수 중앙값 {cases[SCORE].median():.6f}, "
                          f"라벨 불일치 플래그 {int(cases.label_disagreement.sum())}건. "
                          f"임계값과 가까운 UID는 {', '.join(map(str, nearest))}이다.")
    report = f"""# One-Class SVM 최종 Test 평가

저장된 모델의 이상 점수 `-decision_function`에 Validation 95분위수
{THRESHOLD}를 적용했다. Validation은 저장 점수를 재사용했고, Test는 고정 전처리기로
이미 생성된 특징에 모델을 1회 적용했다.

{chr(10).join(table)}

- Validation {validation['rows']}건, 양성 {validation['positives']}건,
  혼동행렬 TN/FP/FN/TP {validation['tn']}/{validation['fp']}/{validation['fn']}/{validation['tp']}
- Test {test['rows']}건, 양성 {test['positives']}건,
  혼동행렬 TN/FP/FN/TP {test['tn']}/{test['fp']}/{test['fn']}/{test['tp']}
- AP는 비보간 평균 정밀도다. FPR은 라벨 음성 관측 중 후보 비율(FP/(FP+TN))이다.
  후보 비율의 분모는 각 분할의 전체 관측 수다. PR 곡선의 점은 고정 임계값의 작동점이다.

Test에서 검토 후보는 {test['tp'] + test['fp']}건이었다. Validation과 비교해
Machine failure 양성 중 후보로 잡힌 관측 수는 {test['tp'] - validation['tp']:+d}건,
라벨 음성 중 후보는 {test['fp'] - validation['fp']:+d}건 달라졌다.

## UID별 오탐·미탐

{chr(10).join(error_rows) or '- 해당 관측 없음'}

전체 UID별 판정은 `test_predictions.csv`, 오탐·미탐 및 임계값과의 점수 차이는
`test_errors.csv`에 기록했다. UID, 원본 행 위치, 라벨과 감사 플래그를 기존
분할 매니페스트와 대조했다. 수치 특징과 UID의 대응은 저장된 전처리 결과의 행 순서에 의존한다.

## 평가 한계

AI4I Test는 과거 전체 데이터 EDA와 Logistic Regression 최종 평가에 사용됐다.
같은 데이터 생성 조건에서 저장된 분할 간 성능을 비교했으며 현장·시간·설비 간
일반화는 미검증이다. Machine failure는 이상탐지의 대리 평가 라벨이며 공정 이상을
포괄하지 않는다. 오탐·미탐은 해당 라벨을 기준으로 집계했다.
이 평가에서는 재학습, 모델 재선택, 임계값 변경을 수행하지 않았다.
중복 실행은 같은 저장소의 `artifacts/ocsvm_final_holdout_execution.json`으로 차단한다.
실패해도 실행 기록을 보존한다.
"""
    (stage / "report.md").write_text(report, encoding="utf-8")
    (stage / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")


def run(config_path=CONFIG):
    """Evaluate one frozen bundle and return its summary.

    Raises FileExistsError for a prior claim and ValueError for invalid inputs.
    Any failure after a claim consumes the run without permitting automatic retry.
    """
    config_path = Path(config_path).resolve()
    if config_path.name != CONFIG.name or config_path.parent.name != "config":
        raise ValueError("Expected config/ocsvm_final_holdout.json")
    artifacts = config_path.parent.parent / "artifacts"
    output = artifacts / "ocsvm_final_holdout"
    ledger = artifacts / "ocsvm_final_holdout_execution.json"
    if ledger.exists() or output.exists() or output.is_symlink():
        raise FileExistsError("One-Class SVM holdout already claimed or evaluated")

    config_hash = _sha256(config_path)
    _, model, threshold, config, hashes = _load(config_path)
    if (threshold != THRESHOLD or config.get("threshold") != THRESHOLD
            or type(config.get("expected_rows")) is not int or config["expected_rows"] < 2
            or set(config.get("test_input_sha256", {})) != set(TEST_FILES)):
        raise ValueError("Invalid frozen holdout policy")
    preproc = artifacts / "preprocessing"
    metadata = preproc / "summary.json"
    validation_path = artifacts / "unsupervised_comparison/validation_scores.csv"
    pinned = {config_path: config_hash, metadata: config["preprocessing_summary_sha256"],
              validation_path: config["validation_scores_sha256"]}
    for key in ("model", "preprocessor", "threshold_source"):
        setting = key if key == "threshold_source" else f"{key}_path"
        pinned[config_path.parent / config[setting]] = hashes[key]
    _check_hashes(pinned)
    schema = json.loads(metadata.read_text(encoding="utf-8"))
    if schema.get("feature_names") != FEATURES or schema.get("target") != TARGET:
        raise ValueError("Preprocessing metadata schema mismatch")
    # Preserve the exact side of the frozen cutoff when reading saved scores.
    validation = pd.read_csv(validation_path, usecols=[*TRACK_COLS, SCORE], converters={SCORE: float})
    validation_tracking = validation[TRACK_COLS]
    val_labels, val_scores = validation[TARGET].to_numpy(), validation[SCORE].to_numpy()
    if (not validation["split"].eq("validation").all() or len(validation) != config["expected_rows"]
            or set(val_labels) != {0, 1} or not np.isfinite(val_scores).all()):
        raise ValueError("Invalid stored Validation scores")
    check_manifest(validation_tracking)

    record = dict(status="claimed", model=MODEL, threshold=THRESHOLD, config_sha256=config_hash,
                  claimed_at_utc=datetime.now(timezone.utc).isoformat(), decision_function_calls=0)
    # A concurrent runner must fail here before either runner reads Test.
    with ledger.open("x", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)
    try:
        frozen_test = {preproc / name: config["test_input_sha256"][name] for name in TEST_FILES}
        _check_hashes(frozen_test)
        manifest = pd.read_csv(preproc / "split_manifest.csv")
        check_manifest(manifest)
        expected_validation = manifest.loc[manifest["split"].eq("validation")].set_index("source_row")
        actual_validation = validation_tracking.set_index("source_row")
        if (len(expected_validation) != len(actual_validation)
                or not expected_validation.reindex(actual_validation.index).equals(actual_validation)):
            raise ValueError("Validation scores disagree with split manifest")
        features, tracking = load_split(preproc, "test", FEATURES, manifest)
        labels = tracking[TARGET].to_numpy()
        if len(features) != config["expected_rows"] or set(labels) != {0, 1}:
            raise ValueError("Unexpected Test row count or label classes")
        record["decision_function_calls"] = 1
        scores = _score_model(MODEL, model, features.to_numpy())
        predictions = tracking.assign(**{SCORE: scores, "is_candidate": scores >= THRESHOLD})
        splits = {"Validation": (val_labels, val_scores), "Test": (labels, scores)}
        results = {name: _evaluate(*data) for name, data in splits.items()}
        _check_hashes(pinned | frozen_test)
        summary = dict(model=MODEL, config_sha256=config_hash, threshold=THRESHOLD, metrics=results,
                       test_minus_validation={key: results["Test"][key] - results["Validation"][key]
                                              for key in COMPARISON_METRICS},
                       label_disagreements=int(tracking.label_disagreement.sum()),
                       bundle_sha256=hashes, test_input_sha256=config["test_input_sha256"],
                       validation_scores_sha256=config["validation_scores_sha256"],
                       decision_function_calls=1)
        with TemporaryDirectory(prefix=".ocsvm-holdout-", dir=artifacts) as temp:
            stage = Path(temp) / "results"
            stage.mkdir()
            _write_results(stage, predictions, splits, summary)
            stage.rename(output)
        record.update(status="completed", completed_at_utc=datetime.now(timezone.utc).isoformat(),
                      output="artifacts/ocsvm_final_holdout")
        update_record(ledger, record)
        return summary
    except Exception as error:
        record.update(status="failed", error_type=type(error).__name__, error=str(error))
        update_record(ledger, record)
        raise


if __name__ == "__main__":
    print(json.dumps(run()["metrics"], indent=2))
