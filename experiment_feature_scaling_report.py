"""Report the measured feature ablation and scaling results."""
from math import isfinite

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

PRIMARY = {"ap": "AP", "precision_at_k": "Precision@K", "recall_at_k": "Recall@K"}
SEED_COLORS = {42: "#16806a", 43: "#d45b23", 44: "#8656a7"}


def _number(value, signed=False):
    return format(value, "+.4f" if signed else ".4f") if isfinite(value) else "미정의"


def _table(header, rows):
    return ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |",
            *("| " + " | ".join(map(str, row)) + " |" for row in rows)]


def write_plot(aggregate, output):
    """Write a PNG of mean paired deltas and per-seed mean paired deltas."""
    experiment = aggregate.loc[~aggregate.variant.str.endswith("0")]
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(11.2, 5.0), layout="constrained")
    for ax, (metric, title) in zip(axes, PRIMARY.items(), strict=True):
        rows = experiment.loc[experiment.metric.eq(metric)]
        position = np.arange(len(rows))
        ax.axvline(0, color="#969da5", linewidth=1)
        ax.axhline(4.5, color="#dce2e8", linewidth=1)
        for seed, color in SEED_COLORS.items():
            ax.scatter(rows[f"seed_{seed}_delta"], position, s=30, color=color, alpha=0.8,
                       label=f"Seed {seed}", zorder=3)
        ax.scatter(rows.paired_delta_mean, position, marker="D", s=34, facecolors="none",
                   edgecolors="#172940", linewidths=1.3, label="Mean", zorder=4)
        ax.set(title=title, xlabel="Paired delta", yticks=position, yticklabels=rows.variant)
        ax.grid(axis="x", color="#e7edf3")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", frameon=False, ncol=4)
    try:
        fig.savefig(output, dpi=160)
    finally:
        plt.close(fig)


def render(summary, tables):
    """Render the Markdown report from computed results, including adoption criteria."""
    agg = tables["aggregate_metrics"].pivot(index="variant", columns="metric")
    screening = summary["adoption_screen"]
    chosen = [variant for variant, row in screening.items() if row["meets_mean_criteria"]]
    consistent = [variant for variant in chosen if len(screening[variant]["seeds_meeting_criteria"]) == 3]
    correlations = tables["feature_correlations"]
    strongest = (correlations.loc[correlations.variant.eq("A0")]
                 .groupby(["feature_a", "feature_b"]).pearson_r.mean()
                 .dropna().sort_values(key=lambda values: values.abs(), ascending=False).head(3))
    types = (tables["type_metrics"].groupby(["variant", "type"])[
        ["ap", "recall", "fpr", "candidate_rate"]].mean())
    gamma = tables["fold_metrics"].groupby("variant").gamma.agg(["min", "max"])
    lines = [
        "# EXP-003 · EXP-004 특징 제거와 스케일링 비교",
        "",
        "## 실험 및 검증",
        "",
        "EXP-001에 저장된 seed 42, 43, 44의 5-fold 배정을 그대로 사용했다. "
        "각 설정의 모든 fold에서 학습 6,400건으로 전처리기와 RBF One-Class SVM을 적합했다. "
        "모델 적합은 라벨 없이 수행했다. 지정값은 nu=0.05, gamma=scale이다. "
        "평가 fold 1,600건 중 점수 상위 80건을 선정했고 동점은 UID 오름차순으로 처리했다.",
        "",
        f"A0·B0의 15개 fold 지표와 OOF 후보 판정이 EXP-001과 일치했다. "
        f"저장 OOF 점수의 최대 절대 차이는 A0 {summary['baseline_max_abs_oof_score_difference']['A0']:.2e}, "
        f"B0 {summary['baseline_max_abs_oof_score_difference']['B0']:.2e}였다. "
        f"총 {summary['settings']['number_of_fits']}개 모델을 적합했고 "
        f"OOF 점수 {summary['settings']['oof_rows']:,}행을 저장했다. "
        f"입력과 EXP-001 산출물 {len(summary['input_and_reference_sha256'])}개가 실행 전후 동일했다. "
        f"실험 프로세스의 보호 경로 열기 시도와 실제 실행 실패는 각각 "
        f"{summary['integrity']['protected_open_attempts']}건과 {len(summary['failures'])}건이었다.",
        "",
        "## 확인된 사실",
        "",
        "아래 표의 지표는 15개 fold의 평균 ± 표본 표준편차다. gamma 범위는 모델이 실제 사용한 값이다.",
        "",
        *_table(("설정", "변경", *PRIMARY.values(), "ROC-AUC", "F1", "F2", "FPR", "후보율", "gamma 범위"),
                 ((v, summary["variants"][v]["description"],
                   *(f"{_number(agg.at[v, ('mean', m)])} ± {_number(agg.at[v, ('std', m)])}"
                     for m in [*PRIMARY, "roc_auc", "f1", "f2", "fpr", "candidate_rate"]),
                   f"{gamma.at[v, 'min']:.6g} ~ {gamma.at[v, 'max']:.6g}") for v in agg.index)),
        "",
        "A 계열은 A0, B 계열은 B0과 같은 fold끼리 비교했다. 아래 평균과 표준편차는 설정에서 기준선을 뺀 값이다. "
        "모든 지표의 fold별 차이와 seed별 평균은 paired_deltas.csv와 aggregate_metrics.csv에 있다. "
        "반복 fold는 관측을 공유하므로 요약은 기술 통계로 해석한다.",
        "",
        *_table(("설정", *PRIMARY.values(), "세 기준을 동시에 충족한 seed"),
                 ((v, *(f"{_number(agg.at[v, ('paired_delta_mean', m)], True)} "
                         f"± {_number(agg.at[v, ('paired_delta_std', m)])}" for m in PRIMARY),
                   ", ".join(map(str, row["seeds_meeting_criteria"])) or "없음") for v, row in screening.items())),
        "",
        "![주요 지표의 paired delta](comparison.png)",
        "",
        "### Type별 OOF 비교",
        "",
        "표는 각 seed에서 fold별 OOF 점수를 합쳐 Type별 지표를 계산한 뒤 세 seed에서 평균한 값이다. "
        "AP에는 별도의 fold 간 점수 보정을 적용하지 않았다. Type별 기준선 차이는 type_metrics.csv에 기록했다.",
        "",
        *_table(("설정", "Type", "AP", "Recall", "FPR", "후보율"),
                 ((variant, kind, *(_number(x) for x in row)) for (variant, kind), row in types.iterrows())),
        "",
        "### 학습 특징의 상관관계",
        "",
        "변환된 모델 입력의 Pearson 상관계수를 학습 fold에서만 계산했다. 표는 A0에서 fold 평균의 절대값이 "
        "큰 세 쌍을 보여준다. 상수 특징이 포함된 쌍의 상관계수는 CSV에서 빈 값으로 기록했다.",
        "",
        *_table(("특징 1", "특징 2", "평균 r"),
                 ((left, right, _number(value)) for (left, right), value in strongest.items())),
        "",
        "## 채택 판단과 추가 검증이 필요한 가설",
        "",
        f"평균 paired AP와 Recall이 개선되고 Precision이 유지되거나 개선된 설정은 "
        f"{', '.join(chosen) or '없음'}이다. 모든 seed에서 세 조건을 충족한 설정은 "
        f"{', '.join(consistent) or '없음'}이다. 운영 설정은 기존 기준선을 유지한다.",
        "",
        "- 특징 제거와 스케일링은 입력 차원 또는 분산을 바꾸고, gamma=scale은 이에 따라 실제 커널 폭을 "
        "함께 바꾼다. 관측된 차이에서 특징·스케일의 영향과 gamma의 영향을 분리하려면 별도 통제 실험이 필요하다.",
        "- Type별 스케일링이 독립 운전 구간에서도 유형별 오류를 줄이는지, 학습 fold에서 관측된 특징 상관관계가 "
        "현장에서도 재현되는지는 미검증이다. 상관관계와 오류 차이는 물리적 고장 원인 확인의 근거로는 부족하다.",
        "",
    ]
    return "\n".join(lines)
