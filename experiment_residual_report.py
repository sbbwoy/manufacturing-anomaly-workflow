"""Plots and evidence-based summary for EXP-013."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiment_domain_report import _n, _table
from experiment_residual_models import DIRECTION_FEATURES, METHODS, RELATIONS

METRICS = ("ap", "roc_auc", "precision_at_k", "recall_at_k", "f1", "f2", "fpr", "candidate_rate")
DISPLAY = ("B0", "B1", "B2", "B3", "B4", "A0", "A1", "A2", "A3", "A4",
           "residual_selected", "conditional_selected", "NESTED")


def _save(fig, file):
    fig.tight_layout()
    fig.savefig(file, dpi=145, metadata={"Software": "EXP-013"})
    plt.close(fig)


def write_plots(tables, stage):
    """Write training distributions, representative held residuals and fold-level metric comparison."""
    ablation = tables["feature_ablation"]
    hist = ablation.loc[ablation.section.eq("training_histogram") & ablation.seed.eq(42) & ablation.fold.eq(1)]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    for ax, name in zip(axes.flat, DIRECTION_FEATURES, strict=True):
        data = hist.loc[hist.features.eq(name)]
        ax.bar(data.bin_left, data.bin_count, width=data.bin_right - data.bin_left, color="#306481", align="edge")
        ax.set(title=name, ylabel="Train rows")
    fig.suptitle("Process variables in original units | seed 42, fold 1")
    _save(fig, stage / "feature_distributions.png")

    res = tables["residual_scores"]
    held = res.loc[res.seed.eq(42) & res.fold.eq(1)]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    for ax, (relation, (target, _)) in zip(axes.flat, RELATIONS.items(), strict=True):
        part = held.loc[held.relation.eq(relation)]
        ax.boxplot([part.loc[part.method.eq(m), "residual"] for m in METHODS],
                   tick_labels=METHODS, showfliers=False)
        ax.axhline(0, linewidth=0.8, color="#999999")
        ax.set(title=f"{relation} | {target}", ylabel="Observed − predicted")
    fig.suptitle("Outer evaluation residuals | seed 42, fold 1")
    _save(fig, stage / "residual_distributions.png")

    metrics = tables["fold_metrics"].loc[lambda d: d.budget.eq(0.05)]
    means = metrics.groupby("model")[["ap", "precision_at_k", "recall_at_k"]].mean().loc[list(DISPLAY)]
    fig, ax = plt.subplots(figsize=(11, 6))
    x = np.arange(len(means))
    for i, (column, label) in enumerate(zip(means, ("AP", "Precision@K", "Recall@K"), strict=True)):
        ax.barh(x + (i - 1) * 0.24, means[column], height=0.22, label=label)
    ax.set(yticks=x, yticklabels=means.index, xlabel="Mean across 15 outer folds")
    ax.invert_yaxis()
    ax.legend(loc="lower right")
    _save(fig, stage / "comparison.png")


def render(summary, tables):
    """Describe numerical results and distinguish exploratory findings from nested comparison."""
    metrics = tables["fold_metrics"].loc[lambda d: d.budget.eq(0.05)]
    means = metrics.groupby("model")[list(METRICS)].mean()
    report = ["# EXP-013 조건부 잔차와 방향성 이상탐지", "",
              "AI4I Train·Validation의 기존 외부 15개 fold에서 공정 검토 후보를 비교했다. "
              "고장 라벨은 실제 공정 이상의 대리 지표다. 모든 적합은 공정 숫자 또는 제품 품질 등급만 사용했다. "
              "내부 3-fold 검증 라벨은 구성 선택에만 사용했다. 평가 fold의 라벨과 분포는 설정 선택 및 보정에 사용하지 않았다.",
              "", "## 동일 5% 후보 예산", "",
              *_table(("모델", "AP", "ROC-AUC", "Precision@K", "Recall@K", "F1", "F2", "FPR", "후보율"),
                     [(name, *map(_n, means.loc[name])) for name in DISPLAY]), "",
              "B0은 A5 OCSVM, B1은 EXP-011 중첩, B2는 EXP-012 보정·튜닝이다. B3(D4 경험적 꼬리)와 "
              "B4(D4 70% + B2 30%)는 반복 사용한 개발 자료에서 얻은 탐색 후보로, 이전 OOF 점수를 재사용했다. "
              "A0~A4와 방향별·회귀별 외부 점수는 사전에 정의한 탐색 비교다. NESTED의 구성은 각 외부 학습 범위에서만 골랐다.",
              "", "## D4 특징과 이상 방향", ""]
    ablation = tables["feature_ablation"].loc[lambda x: x.section.eq("performance") & x.budget.eq(0.05)]
    best = ablation.groupby("model").ap.mean().idxmax()
    overlap = tables["model_complementarity"].groupby(["left", "right"])[
        ["spearman", "jaccard", "only_left_positive", "only_right_positive"]].mean()
    report += [f"특징 제거 비교의 최고 평균 AP는 {best}의 {_n(means.loc[best, 'ap'])}였다. "
               "A0은 Torque와 Torque×Tool wear 개별 이상 점수의 최대값이다. "
               "특징 분포와 상관은 학습 fold만 사용해 계산했다.", "",
               *_table(("비교", "Spearman", "후보 Jaccard", "왼쪽 단독 양성", "오른쪽 단독 양성"),
                      [(f"{a} / {b}", *map(_n, overlap.loc[(a, b)]))
                       for a, b in (("A0", "A1"), ("A0", "A2"), ("A1", "A2"), ("B4", "NESTED"))]), ""]
    directions = tables["directional_tail_metrics"].loc[lambda x: x.budget.eq(0.05)]
    direction_means = directions.groupby(["feature", "side"]).ap.mean().unstack()
    report += [*_table(("특징", "양측 AP", "상측 AP", "하측 AP"),
                      [(f, *map(_n, direction_means.loc[f, ["two_sided", "upper", "lower"]]))
                       for f in DIRECTION_FEATURES]), "",
               "방향성 점수는 동점을 양쪽 꼬리 확률에 포함하고 1건을 더해 0 확률을 피했다. "
               "양측은 작은 꼬리 확률의 두 배를 1로 제한했다. 높은 부하와 극단 회전수가 위험할 수 있다는 공학적 가설은 "
               "이 비교로 검증된 실제 고장 메커니즘과 구분해야 한다. 외부 라벨을 써서 방향을 선택하지 않았다.", "",
               "## 잔차 및 Type 보정", ""]
    residual = means.loc[means.index.str.startswith("R")]
    best_res = residual.ap.idxmax()
    report += [f"회귀별 외부 탐색에서 최고 평균 AP는 {best_res}의 {_n(residual.loc[best_res, 'ap'])}였다. "
               f"내부에서만 선택한 잔차의 AP는 {_n(means.loc['residual_selected', 'ap'])}였다. "
               "회귀 목표는 원 단위 공정 변수다.", "",
               "학습 범위에서 80%로 모델을 적합하고 나머지 20%에서 같은 모델의 잔차와 ECDF 기준을 구했다. "
               "MAD가 0이면 표준편차, 둘 다 0이면 단위 척도를 썼다. "
               "분위수 회귀는 0.1/0.5/0.9 분위수를 적합하고 교차하는 두 경계를 재정렬했다. "
               "다른 회귀의 구간은 보정 예측값 사분위를 기준으로 잔차의 10–90% 분위수를 구하고 "
               "한 구간에서 20건 미만이면 전체 보정 잔차로 대체했다. 모델별 보정·평가 원점수의 분위수와 표준편차, 보정 기준 범위 밖 비율, 고유값 수 및 순위 변화를 residual_diagnostics.csv에 기록했다.", "",
               "C0은 전체 D4 경험적 꼬리, C1은 Type별 경험적 꼬리, C2는 Type별 강건 Z, C3은 Type별 OCSVM, "
               "C4는 Type별 R4 Huber 절대 잔차다. 적합 40건 또는 보정 20건 미만이나 미지 Type은 "
               "해당 방법의 전체 분포 점수로 대체한다. C4의 미지 등급 더미는 기준 범주와 동일하게 0으로 인코딩한다. Type은 제품 품질 등급이다. 기본 후보는 전체에서 UID 동점 처리로 선택하고 "
               "C1의 Type별 비례 할당은 동일 후보 총량의 별도 정책으로 평가했다.", ""]
    typed = tables["conditional_type_metrics"].loc[lambda x: x.budget.eq(0.05) & x.Type.ne("overall")
                                                   & x.model.isin(["B4", "C1", "NESTED"])]
    typed = typed.groupby(["model", "policy", "Type"])[["recall_at_k", "fpr", "candidate_rate"]].mean()
    report += [*_table(("모델", "정책", "Type", "Recall", "FPR", "후보율"),
                      [(*key, *map(_n, row)) for key, row in typed.iterrows()]), "",
               "## D4 통합과 재학습 안정성", "",
               "기존 B3/B2 점수를 이용한 가중치 0.5/0.7/0.9/1.0 비교는 저장 OOF의 탐색 결과다. "
               "중첩 검증은 D4 단독 및 D1/D2/D5/잔차/Type 중 한 보완 점수만 더하는 16개 구성을 비교했다. "
               "내부 평균 AP 우선, Recall·Precision·AP 표준편차 순으로 선택했다. "
               "각 보정 분할의 UID 해시 및 행 수는 selected_configurations.csv에 기록했다.", "",
               *_table(("선택", "외부 fold 수"), list(summary["selection_counts"].items())), ""]
    selected = tables["selected_configurations"].loc[lambda x: x.stage.eq("outer_fit")]
    pooled = int((selected.complement.eq("conditional") & selected.conditional.eq("C0")).sum())
    if pooled:
        report += [f"{pooled}개 fold에서 선택된 C0은 D4와 동일한 전체 분포 경험적 꼬리 점수다. "
                   "이 fold의 50:50 표기는 동일 점수를 더한 것이므로 결과는 D4 단독과 같다. "
                   "동일 지표일 때는 사전 정의한 구성 ID 순으로 결정했다.", ""]
    comparisons = tables["paired_deltas"].loc[lambda x: x.model.eq("NESTED") & x.budget.eq(0.05)]
    paired = comparisons.groupby(["reference", "metric"]).delta.mean().unstack()
    report += [*_table(("기준", "Δ AP", "Δ Precision", "Δ Recall", "Δ F2", "Δ FPR"),
                      [(ref, *(_n(paired.loc[ref, value], signed=True)
                               for value in ("ap", "precision_at_k", "recall_at_k", "f2", "fpr")))
                       for ref in paired.index]), ""]
    stability = tables["candidate_stability"].groupby(["model", "scheme"]).jaccard.mean()
    report += [*_table(("모델", "재학습 방식", "후보 Jaccard"), [(*k, _n(v)) for k, v in stability.items()]), ""]
    time = metrics.loc[metrics.model.eq("NESTED"), ["selection_seconds", "fit_seconds", "score_seconds"]].mean()
    report += [f"NESTED의 외부 fold당 평균 실측 시간은 내부 선택 {time.iloc[0]:.3f}초, "
               f"선택 구성의 적합 {time.iloc[1]:.3f}초, 점수 계산 {time.iloc[2]:.3f}초였다. "
               "앞선 참조는 저장 점수를 사용했다. 회귀 보정 점수 계산에는 보정과 평가 배치가 모두 포함된다.", "",
               "## 보조 후보 예산", ""]
    budgets = tables["fold_metrics"].loc[lambda x: x.model.isin(["B3", "B4", "NESTED"])]
    budgets = budgets.groupby(["model", "budget"])[["precision_at_k", "recall_at_k", "fpr"]].mean()
    report += [*_table(("모델", "후보 예산", "Precision", "Recall", "FPR"),
                      [(model, f"{budget:.0%}", *map(_n, row)) for (model, budget), row in budgets.iterrows()]), "",
               "## 판단과 미검증 항목", ""]
    for label, metric in (("AP", "ap"), ("Precision", "precision_at_k"), ("Recall", "recall_at_k")):
        eligible = means.loc[list(DISPLAY)]
        winner = eligible[metric].idxmax()
        exploratory = means[metric].idxmax()
        report.append(f"- 주요 비교군의 최고 평균 {label}는 {winner}의 {_n(eligible.loc[winner, metric])}였다. "
                      f"개별 방향·잔차까지 포함한 최고값은 {exploratory}의 {_n(means.loc[exploratory, metric])}였다.")
    report += ["- 확인된 사실은 동일 외부 fold에서의 대리 라벨 지표와 후보 중복이다. 합집합의 후보 수는 "
               "증가하므로 고정 5%와 직접 비교하지 않는다. 재학습 후보 민감도는 실제 탐지 정확도와 구별한다.",
               "- 물리적 관계에서 벗어난 잔차나 상측 점수가 원인 분석에 도움이 될 수 있다는 점은 가설이다. "
               "관측별 공정 원 단위 값과 학습 중앙값 기준 IQR 이탈은 후보 검토에 사용한다.",
               "- 독립 현장 데이터의 성능과 실제 공정 이상 여부, 고장 원인, 배포 시 지연 시간은 미검증이다. "
               "중첩 검증 이후에도 개발 자료를 반복 사용한 선택 편향이 남는다. 운영 모델은 기존 설정을 유지한다.", "",
               f"허용 입력 및 선행 산출물 {len(summary['input_and_reference_sha256'])}개 SHA-256이 전후 일치했고 "
               f"실험의 보호 경로 접근 시도는 {summary['integrity']['protected_open_attempts']}건이었다.", ""]
    return "\n".join(report)