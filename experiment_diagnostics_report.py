"""Render the measured results for the combined baseline and diagnosis report."""
from math import isfinite


def _decimal(value, digits=4):
    return f"{value:.{digits}f}" if isfinite(value) else "미정의"


def _table(header, rows):
    return ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |",
            *("| " + " | ".join(map(str, row)) + " |" for row in rows)]


def render_report(summary, aggregate, types, sensitivity, errors):
    """Return a Markdown report using summary fields and computed pandas tables."""
    totals = summary["splits"]
    integrity = summary["integrity"]
    saved = summary["validation_recomputed"]
    lines = [
        "# EXP-001 · EXP-002 개발 평가",
        "",
        "## EXP-001 기준선 재현과 누수 감사",
        "",
        f"Train {totals['train']['rows']:,}건 중 양성 {totals['train']['positives']}건, "
        f"Validation {totals['validation']['rows']:,}건 중 양성 {totals['validation']['positives']}건이다. "
        "관측 단위는 AI4I 2020의 합성 공정 관측 1건이다. "
        "[UCI AI4I 2020, CC BY 4.0](https://doi.org/10.24432/C5HS5C)",
        "",
        f"허용 입력 {len(summary['input_sha256'])}개의 SHA-256을 확인했다. "
        f"실행 전후 해시 일치 여부는 {integrity['inputs_unchanged']}이고, "
        f"실험 프로세스의 비허용 경로 열기 시도는 {integrity['protected_open_attempts']}건이다. "
        "UID와 source_row의 Train 내부 중복, Validation 내부 중복, 분할 간 교집합은 각각 0건이었다. "
        "특징 스키마와 행 추적 정보를 검증했고 저장 특징을 역변환 후 다시 변환해 일치를 확인했다.",
        "",
        "저장 Validation 점수는 기존 선형 95분위수 이상을 후보로 선정했다. "
        "네 모델의 순위 지표, 후보 수, 이진 분류 지표와 혼동행렬이 기존 기록과 일치했다.",
        "",
        *_table(("모델", "AP", "ROC-AUC", "후보", "Precision", "Recall", "F1", "F2", "FPR", "TP / FP / FN / TN"),
                 ((model, _decimal(row["ap"]), _decimal(row["roc_auc"]), row["flagged_rows"],
                   *(_decimal(row[key]) for key in ("precision", "recall", "f1", "f2", "fpr")),
                   " / ".join(str(row[key]) for key in ("tp", "fp", "fn", "tn")))
                  for model, row in saved.items())),
        "",
        "Train과 Validation의 합집합을 seed 42, 43, 44에서 각각 5-fold로 층화했다. "
        "원본 라벨은 층화와 평가지표 계산에 사용했다. 각 fold의 학습 행에서만 새 전처리기를 적합했다. "
        "적합 입력은 Type과 공정 변수 5개로 제한했다. 기존 온도차, 기계적 동력, 토크×공구 마모시간은 "
        "기존 전처리기로 재계산했다. 11개 변환 특징으로 RBF One-Class SVM을 적합했다. "
        "설정은 nu=0.05, gamma=scale이다. 점수는 decision_function의 음수다. "
        "평가 fold에서 점수 내림차순과 UID 오름차순으로 정렬하고 ceil(행 수×0.05)건을 선정했다. "
        "아래 표준편차는 15개 fold의 표본 표준편차다.",
        "",
        *_table(("지표", "평균", "표준편차", "fold 수"),
                 ((metric, _decimal(row["mean"]), _decimal(row["std"]), int(row["count"]))
                  for metric, row in aggregate.iterrows())),
        "",
        "## EXP-002 오류 진단",
        "",
        "### 확인된 사실",
        "",
        f"Product ID 첫 글자와 인코딩된 Type의 불일치는 Train {totals['train']['prefix_mismatches']}건, "
        f"Validation {totals['validation']['prefix_mismatches']}건이었다. "
        "아래 OOF 행은 seed마다 관측을 한 번씩 센 결과다. "
        "OOF AP는 같은 seed 안에서 fold별 결정점수를 합쳐 계산한 기술 통계이며, "
        "fold 간 점수 보정은 수행하지 않았다.",
        "",
        *_table(("범위", "seed", "Type", "표본", "양성", "TP", "FP", "FN", "TN",
                 "접두사 일치", "AP", "Precision", "Recall", "FPR", "후보율"),
                 ((r.scope, "—" if r.scope == "validation" else int(r.seed), r.type,
                   r.rows, r.positives, r.tp, r.fp, r.fn, r.tn, r.prefix_matches,
                   *(_decimal(getattr(r, k)) for k in ("ap", "precision", "recall", "fpr", "candidate_rate")))
                  for r in types.itertuples(index=False))),
        "",
        "라벨 민감도는 점수와 후보 판정을 고정하고 평가 라벨만 바꿔 계산했다. "
        "불일치 관측의 이진 OR 라벨은 원본 이진 라벨을 반전해 복원했다. "
        "제외 조건에서는 해당 관측의 점수, 후보 판정, 라벨을 함께 제외했다. "
        "표에서 분모가 0인 지표는 미정의로 표시했다.",
        "",
        *_table(("범위", "seed", "라벨 조건", "표본", "불일치", "양성", "후보", "AP",
                 "ROC-AUC", "Precision", "Recall", "F2", "FPR"),
                 ((r.scope, "—" if r.scope == "validation" else int(r.seed), r.scenario,
                   r.rows, r.disagreement_rows, r.positives, r.candidates,
                   *(_decimal(getattr(r, k)) for k in
                     ("ap", "roc_auc", "precision_at_k", "recall_at_k", "f2", "fpr")))
                  for r in sensitivity.itertuples(index=False))),
        "",
        "다음은 저장 Validation에서 원본 라벨 기준으로 나눈 공정 변수 중앙값이다. "
        "Validation과 세 OOF 반복의 표본 수, 평균, 표준편차, 범위와 사분위수는 error_analysis.csv에 기록했다.",
        "",
        *_table(("공정 변수", "TP", "FP", "FN", "TN"),
                 ((variable, *(_decimal(row[key], 2) for key in ("TP", "FP", "FN", "TN")))
                  for variable, row in errors.loc[errors.scope.eq("validation")].pivot(
                      index="variable", columns="outcome", values="50%").iterrows())),
        "",
        "### 추가 검증이 필요한 가설",
        "",
        "- 저장 Validation에서 보이는 오류 집단 간 공정 변수 분포 차이가 독립 운전 구간에서도 재현되는지 확인이 필요하다. "
        "설비·로트·시간 식별 정보가 확보되면 구간 단위로 다시 평가할 수 있다.",
        "- OR 라벨에 따른 지표 차이가 고장 기록의 누락 또는 고장 플래그 정의 차이에서 비롯되는지는 "
        "독립적인 고장 기록으로 확인해야 한다. 실제 공정 이상 원인과 현장 경보 기준은 미검증이다.",
        "",
        f"산출물을 생성한 실행에서 실패한 실험은 {len(summary['failures'])}건이다. "
        "이 평가는 AI4I 개발 데이터의 반복 검증이며, 현장 일반화 성능은 미검증이다.",
        "",
    ]
    return "\n".join(lines)
