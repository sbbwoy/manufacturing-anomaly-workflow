"""Report development candidate budgets, complementarity, and nested ensembles."""
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd

import experiment_threshold_ensemble_core as core

LABELS = {core.PRIMARY: "OCSVM tuned", core.A0: "A0 OCSVM default", core.A5: "A5 OCSVM default",
          "iforest": "Isolation Forest", "lof": "LOF", "pca": "PCA", "ae01": "AE-01"}
MEASURES = ["ap", "precision_at_k", "recall_at_k", "f2", "fpr", "candidate_rate"]


def _table(header, rows):
    return ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |",
            *("| " + " | ".join(map(str, row)) + " |" for row in rows)]


def _n(x):
    return f"{x:.4f}" if np.isfinite(x) else "미정의"


def _d(x):
    return f"{x:+.4f}" if np.isfinite(x) else "미정의"


def write_plot(tables, output):
    """Save a plot of candidate budget and exploratory fixed-budget deltas."""
    budget = tables["budget_metrics"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    for model, color in zip((core.PRIMARY, "iforest", "pca", "lof", "ae01"),
                            ("#245980", "#bf602d", "#55744e", "#74519a", "#a1495d")):
        data = budget.loc[budget.model.eq(model)].groupby("budget").recall_at_k.mean()
        axes[0].plot(data.index * 100, data, marker="o", label=LABELS[model], color=color)
    axes[0].set(xlabel="Candidate budget (%)", ylabel="Recall@K (failure proxy)", title="Budget trade-off",
                xticks=[1, 3, 5, 10])
    axes[0].legend(frameon=False, fontsize=8)
    paired = tables["paired_deltas"]
    view = paired.loc[paired.scope.eq("screening") & paired.reference.eq(core.PRIMARY)
                      & paired.metric.eq("ap")].groupby("ensemble").delta.agg(["mean", "std"])
    view = view.loc[list(core.ENSEMBLES)]
    at = np.arange(len(view))
    axes[1].axvline(0, color="#8d99a3", linewidth=1)
    axes[1].errorbar(view["mean"], at, xerr=view["std"], fmt="o", color="#245980", capsize=3)
    axes[1].set(yticks=at, yticklabels=view.index, xlabel="Paired AP delta (mean ± SD)",
                title="Exploratory screening")
    axes[1].invert_yaxis()
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    try:
        fig.savefig(output, dpi=160)
    finally:
        plt.close(fig)


def render(summary, tables):
    """Render observed findings, selection rules, and unverified hypotheses."""
    budget = tables["budget_metrics"]
    prim = budget.loc[budget.model.eq(core.PRIMARY)]
    avg = prim.groupby("budget").mean(numeric_only=True)
    increments = prim.groupby("budget")[["additional_candidates", "additional_proxy_tp"]].sum()
    threshold = tables["threshold_comparison"]
    fixed = threshold.loc[threshold.model.eq(core.PRIMARY)].groupby(
        ["budget", "method"])[["candidates", "precision_at_k", "recall_at_k", "fpr"]].mean()
    screened = tables["ensemble_screening"].groupby("ensemble")[MEASURES].mean().loc[list(core.ENSEMBLES)]
    scores = tables["ensemble_nested_metrics"].groupby("method")[MEASURES].mean()
    pairs = tables["paired_deltas"]
    selected = pairs.loc[pairs.scope.eq("nested_batch_rank") & pairs.reference.eq(core.PRIMARY)]
    paired = selected.groupby("metric").delta.agg(["mean", "std"])
    by_seed = selected.groupby(["seed", "metric"]).delta.mean().unstack()
    comparison = paired["mean"]
    meets = comparison.ap > 0 and comparison.recall_at_k > 0 and comparison.precision_at_k >= 0
    marginal = increments.additional_candidates / increments.additional_proxy_tp.replace(0, np.nan)
    promising = screened.loc[(screened.ap > screened.at["E0", "ap"])
                             & (screened.recall_at_k > screened.at["E0", "recall_at_k"])
                             & (screened.precision_at_k >= screened.at["E0", "precision_at_k"])].index
    complement = tables["model_complementarity"].groupby(["left", "right"])[
        ["jaccard", "common_candidates", "left_only_candidates", "right_only_candidates",
         "common_proxy_tp", "left_only_proxy_tp", "right_only_proxy_tp", "union_candidates",
         "union_proxy_tp"]].mean()
    rank = tables["rank_correlations"].groupby(["left", "right"]).spearman.mean()
    type_data = tables["type_metrics"]
    stable = tables["candidate_stability"].groupby(["source", "model", "scheme"]).jaccard.agg(["mean", "std"])
    diag = tables["candidate_explanations"]
    candidates = diag.loc[diag.flag_nested_candidate]
    largest = pd.Series({name: candidates[f"iqr_deviation_{name}"].abs().median()
                         for name in core.NUMERIC}).nlargest(3)
    selected_type = type_data.loc[(type_data.scope.eq("nested") & type_data.method.eq("batch_rank"))
                                  | (type_data.scope.eq("budget") & type_data.budget.eq(0.05)
                                     & type_data.model.isin([core.PRIMARY, core.A0]))]
    selected_type = selected_type.groupby(["model", "type"])[["candidate_rate", "recall_at_k", "fpr"]].mean()
    lines = [
        "# EXP-007 · EXP-008 후보 예산과 순위 앙상블",
        "",
        "목표는 공정 이상 후보 탐지다. 고장 라벨은 AP와 후보 지표를 계산하기 위한 대리 라벨이다. "
        "EXP-001의 외부 15개 fold와 A5의 표준화된 수치 특징 8개를 사용했다. "
        "A5 튜닝 OCSVM은 nu=0.03, gamma=0.01이며 A0 기본 OCSVM도 비교 기준으로 보존했다.",
        "",
        "## EXP-007 후보 예산",
        "",
        "같은 fold에서 점수 내림차순, UID 오름차순으로 ceil(예산×행 수)개를 선택했다. "
        "아래 값은 A5 튜닝 OCSVM의 fold 평균이다. 1,000건 검토량의 분모는 공정 관측이다. "
        "추가 검토량은 직전 예산 대비 후보 수 차이의 합을 추가 대리 양성 탐지 수의 합으로 나눴다. "
        "분모가 0인 fold의 비율은 CSV에서 빈 값이다. 모델별 및 Type별 결과는 CSV에 있다.",
        "",
        *_table(("예산", "후보", "Precision@K", "Recall@K", "F1", "F2", "FPR",
                 "관측 1,000건당 검토", "추가 대리 TP 1건당 검토"),
                 ((f"{q:.0%}", f"{r.candidates:.0f}", *(_n(r[m]) for m in
                   ["precision_at_k", "recall_at_k", "f1", "f2", "fpr"]),
                   f"{r.review_per_1000_observations:.1f}",
                   "미정의" if not np.isfinite(marginal[q]) else f"{marginal[q]:.2f}")
                  for q, r in avg.iterrows())),
        "",
        "고정 임계값은 해당 외부 학습 범위의 내부 3-fold OOF 점수를 모아 상위 꼬리 경계로 정했다. "
        "외부 평가 배치에서 경계값 이상인 관측을 고르므로 후보 수가 변하고 동점을 포함한다. "
        "내부 모델의 학습 행 수 차이와 배치 분포 변화가 고정 기준에 영향을 줄 수 있다. "
        "AE-01의 학습 기준 점수를 얻기 위한 별도 재학습은 하지 않아 고정 임계값 비교에서 제외했다.",
        "",
        *_table(("예산", "OCSVM 방식", "평균 후보", "Precision", "Recall", "FPR"),
                 ((f"{q:.0%}", method, f"{r.candidates:.2f}",
                   *(_n(r[m]) for m in ["precision_at_k", "recall_at_k", "fpr"]))
                  for (q, method), r in fixed.iterrows())),
        "",
        "비용 자료와 공정 이상 정답이 확보되면 후보 예산별 검토 부담과 누락 위험을 다시 평가할 수 있다. "
        "이 개발 데이터에서 최적 운영 예산은 미정이다.",
        "",
        "## EXP-008 상호 보완성과 탐색적 앙상블",
        "",
        "동일 fold·UID의 저장 점수를 정렬하고 점수가 클수록 이상인 방향을 확인했다. "
        "AE-01은 기존 초기화 seed 세 개의 관측별 점수 평균을 사용했다. "
        "아래 보완성은 각 모델의 5% 후보 간 비교다. 합집합은 별도로 늘어난 예산이며 5% 정책의 성능과 직접 비교할 수 없다.",
        "",
        *_table(("모델 쌍", "Spearman", "Jaccard", "공통 후보", "좌/우 단독 후보",
                 "공통 대리 TP", "좌/우 단독 대리 TP", "합집합 후보", "합집합 대리 TP"),
                 ((f"{LABELS[a]} / {LABELS[b]}", _n(rank[a, b]), _n(r.jaccard),
                   f"{r.common_candidates:.1f}", f"{r.left_only_candidates:.1f} / {r.right_only_candidates:.1f}",
                   f"{r.common_proxy_tp:.1f}", f"{r.left_only_proxy_tp:.1f} / {r.right_only_proxy_tp:.1f}",
                   f"{r.union_candidates:.1f}", f"{r.union_proxy_tp:.1f}")
                  for (a, b), r in complement.iterrows())),
        "",
        "탐색에서는 각 모델의 배치 중간 순위 백분위를 E0–E10의 지정 가중치로 평균했다. "
        "AE-02는 순위 앙상블에 포함하지 않았다. 아래 외부 자료 탐색 결과는 중첩 가중치 선정에 전달하지 않았다.",
        "",
        *_table(("앙상블", "AP", "Precision@K", "Recall@K", "F2", "FPR"),
                 ((code, *(_n(r[m]) for m in MEASURES if m != "candidate_rate"))
                  for code, r in screened.iterrows())),
        "",
        ("탐색 평균에서 AP·Recall 개선과 Precision 비악화를 모두 충족한 조합은 "
         + ", ".join(promising) + "이었다." if len(promising)
         else "탐색 평균에서 AP·Recall 개선과 Precision 비악화를 모두 충족한 조합은 없었다."),
        "",
        "![후보 예산과 탐색적 앙상블의 비교](comparison.png)",
        "",
        "## EXP-008 중첩 검증",
        "",
        "중첩 단계의 후보를 E0–E8로 고정한 뒤 내부 3-fold에서 모델과 전처리기를 독립 적합했다. "
        "운영 후보의 재학습 비용을 고려해 AE 조합은 저장 점수를 이용한 탐색 범위에 두었다. "
        "OCSVM 설정은 같은 외부 학습 범위에서 수행한 EXP-005의 내부 탐색 기록으로 재선정해 검증했다. "
        "내부 평균 AP가 최고값과 0.001 이내인 조합에서 평균 F2, AP 표준편차, 모델 수, AP, 조합 순으로 선택했다. "
        "외부 점수는 동일 외부 학습 fold에서 이미 적합한 EXP-006 결과를 재사용했다.",
        "",
        f"외부 15개 fold에서 선택된 조합은 {', '.join(f'{k} {v}회' for k, v in summary['selected_counts'].items())}였다.",
        "",
        *_table(("방식", "AP", "Precision", "Recall", "F2", "FPR", "후보율"),
                 ((method, *(_n(r[m]) for m in MEASURES)) for method, r in scores.iterrows())),
        "",
        "배치 순위는 평가 배치의 상대 순위를 사용해 후보 수를 고정한다. 학습 ECDF는 같은 절대 점수에 "
        "배치와 무관하게 같은 변환을 적용한다. 학습 ECDF 상위 5% 행은 점수 변환의 고정 예산 효과를 비교하며, "
        "학습 ECDF 고정 임계값은 실제 배치에서 후보 수를 변동시킨다.",
        "",
        "아래 차이는 동일 fold·동일 5% 예산의 중첩 배치 순위에서 A5 튜닝 OCSVM을 뺀 값이다. "
        "A0와 비교한 차이, 고정 변환 후 상위 5%의 차이도 paired_deltas.csv에 있다.",
        "",
        *_table(("지표", "평균 Δ", "Δ 표준편차", "seed 42 / 43 / 44 평균 Δ"),
                 ((m, _d(paired.at[m, "mean"]), _n(paired.at[m, "std"]),
                   " / ".join(_d(by_seed.at[seed, m]) for seed in (42, 43, 44)))
                  for m in ("ap", "precision_at_k", "recall_at_k", "f2", "fpr"))),
        "",
        "Type 표는 fold별 지표 평균이며 해당 Type에 양성 관측이 없는 fold의 Recall은 평균에서 제외했다.",
        "",
        *_table(("비교", "Type", "후보율", "Recall", "FPR"),
                 ((model, kind, *(_n(x) for x in r)) for (model, kind), r in selected_type.iterrows())),
        "",
        "### 안정성과 설명력",
        "",
        "외부 평가 행을 고정하고 모델별로 동일한 90% 학습 부분집합 세 개를 재적합했다. "
        "선택 가중치는 유지했다. AE-01의 초기화 안정성과 A0 안정성은 EXP-006 기록을 별도 출처로 포함했다.",
        "",
        *_table(("출처", "모델", "방식", "평균 Jaccard", "표준편차"),
                 ((src, model, scheme, _n(r["mean"]), _n(r["std"]))
                  for (src, model, scheme), r in stable.iterrows())),
        "",
        f"후보 설명 {len(diag):,}행에는 다섯 모델의 후보 플래그, 합의 수, 단독 탐지, 원 단위 특징, "
        "외부 학습 중앙값 대비 원 단위 차이와 IQR 단위 이탈, AE-01의 특징별 복원 제곱오차를 기록했다. "
        "IQR이 0인 특징의 이탈은 미정의다. 합의율은 실제 이상 정확도를 의미하지 않으며 변수 이탈과 복원 오차는 "
        "물리적 고장 원인을 확정하는 증거가 아니다.",
        "",
        "중첩 배치 후보에서 절대 IQR 이탈의 중앙값이 큰 세 특징이다. 각 행의 기준은 해당 외부 학습 fold의 중앙값이다.",
        "",
        *_table(("공정 특징", "후보 원 단위 중앙값", "원 단위 이탈 중앙값", "절대 IQR 이탈 중앙값"),
                 ((name, _n(candidates[f"raw_{name}"].median()),
                   _d(candidates[f"raw_delta_{name}"].median()), _n(value))
                  for name, value in largest.items())),
        "",
        "### 채택 판단과 미검증 항목",
        "",
        "동일한 5% 예산의 paired 차이와 Type별 성능, 후보 안정성, 앙상블 구성 모델 수를 함께 비교했다. "
        "중첩 배치 순위는 평균 AP·Recall 개선과 Precision 비악화 조건을 "
        + ("충족했다." if meets else "충족하지 못했다.") + " "
        "반복 fold의 독립성을 전제로 한 유의성 검정은 수행하지 않았다. 운영 모델과 경보 설정은 기존 구성을 유지한다.",
        "",
        "- 후보 보완성이 독립 설비·운전 구간에서 실제 공정 이상을 더 잘 포착하는지는 미검증이다.",
        "- 학습 점수 분포의 이동이 실제 검토량에 미치는 영향과 운영 비용은 현장 자료가 필요하다.",
        "",
        f"허용 입력과 선행 산출물 {len(summary['input_and_reference_sha256'])}개의 해시가 유지됐다. "
        f"보호 경로 열기 시도와 실제 실험 실패는 각각 {summary['integrity']['protected_open_attempts']}건, "
        f"{len(summary['failures'])}건이었다.",
        "",
    ]
    return "\n".join(lines)
