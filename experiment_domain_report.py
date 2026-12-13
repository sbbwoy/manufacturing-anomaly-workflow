"""Observed findings and method provenance for the two development experiments."""
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from experiment_domain_evaluation import INTEGRATIONS
from experiment_domain_models import DOMAINS, METHODS

HEAD = ("AP", "ROC-AUC", "Precision", "Recall", "F1", "F2", "FPR", "후보율")
VALUES = ("ap", "roc_auc", "precision_at_k", "recall_at_k", "f1", "f2", "fpr", "candidate_rate")


def _table(header, rows):
    return ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |",
            *("| " + " | ".join(map(str, row)) + " |" for row in rows)]


def _n(x, signed=False):
    return format(x, "+.4f" if signed else ".4f") if np.isfinite(x) else "미정의"


def _means(tables):
    folds = tables["fold_metrics"]
    exp11 = folds.loc[folds.experiment.eq("EXP-011") & folds.scope.eq("overall")]
    five = exp11.loc[exp11.budget.eq(.05)]
    means = five.groupby("model")[list(VALUES)].mean()
    return exp11, five, means


def write_plot(tables, output):
    """Plot fixed domain AP and integration AP differences at the common budget."""
    _, _, means = _means(tables)
    grid = np.array([[means.at[f"{d}_{m}", "ap"] for m in METHODS] for d in DOMAINS])
    names = [*INTEGRATIONS, "NESTED"]
    paired = tables["paired_deltas"]
    y = (paired.loc[paired.budget.eq(.05) & paired.metric.eq("ap")]
         .groupby("model").delta.agg(["mean", "std"]).loc[names])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), layout="constrained")
    ax, comparison = axes
    heat = ax.imshow(grid, cmap="YlGnBu", aspect="auto")
    ax.set(xticks=range(len(METHODS)), xticklabels=["Robust Z", "Tail", "OCSVM", "IF", "MCD"],
           yticks=range(len(DOMAINS)), yticklabels=list(DOMAINS), title="Standalone domain AP")
    for i, j in np.ndindex(grid.shape):
        color = "white" if grid[i, j] > grid.mean() else "#172238"
        ax.text(j, i, f"{grid[i, j]:.3f}", color=color, ha="center", va="center", fontsize=9)
    fig.colorbar(heat, ax=ax, label="AP (failure proxy)")
    locations = np.arange(len(names))
    comparison.axvline(0, color="#888e97", linewidth=1)
    comparison.errorbar(y["mean"], locations, xerr=y["std"], fmt="o", color="#235878", capsize=3)
    comparison.axhline(len(INTEGRATIONS) - .5, color="#aebac3", linewidth=1)
    comparison.set(yticks=locations, yticklabels=names, xlabel="Paired AP delta vs G0 (mean ± SD)",
                   title="Integration comparison")
    comparison.invert_yaxis()
    comparison.grid(axis="x", alpha=.25)
    comparison.spines[["top", "right"]].set_visible(False)
    try:
        fig.savefig(output, dpi=160)
    finally:
        plt.close(fig)


def render(summary, tables):
    """Render measured results, missing data, and transfer limitations."""
    exp11, _, means = _means(tables)
    distribution = tables["failure_type_distribution"].loc[lambda x: x.split.eq("all")]
    proxy = tables["fold_metrics"].loc[lambda x: x.experiment.eq("EXP-010")]
    saved_proxy = proxy.groupby("model")[["positives", "tp", "fn", "ap", "recall_at_k"]].mean()
    pairs = tables["paired_deltas"]
    nested = pairs.loc[pairs.budget.eq(.05) & pairs.model.eq("NESTED")]
    delta = nested.groupby("metric").delta.agg(["mean", "std"])
    seed = nested.groupby(["seed", "metric"]).delta.mean().unstack()
    by_type = tables["fold_metrics"].loc[lambda x: x.scope.eq("type") & x.budget.eq(.05)
                                      & x.model.isin(["G0", "NESTED"])].groupby(
                                          ["model", "type"])[["recall_at_k", "fpr", "candidate_rate"]].mean()
    calibration = tables["domain_correlations"]
    domain_pairs = calibration.loc[calibration.analysis.eq("pair") & calibration.profile.eq("fixed_ocsvm")]
    domain_pairs = domain_pairs.groupby(["left", "right"])[
        ["spearman", "jaccard", "left_only_proxy_tp", "right_only_proxy_tp", "union_candidates"]].mean()
    scale = calibration.loc[calibration.analysis.eq("calibration")
                            & calibration.left_method.isin([f"{d}_ocsvm" for d in DOMAINS])]
    scale = scale.groupby("left_method")[["training_p05", "training_p95", "held_p05", "held_p95",
                                         "ecdf_zero_rate", "ecdf_one_rate"]].median()
    stability = tables["candidate_stability"].groupby("model").jaccard.agg(["mean", "std"])
    explanations = tables["candidate_explanations"]
    selected = tables["selected_configurations"].loc[
        lambda x: x.level.eq("domain") & x.selected]
    method_counts = selected.groupby(["domain", "configuration"]).size()
    chosen = summary["selected_counts"]
    meets = (delta.at["ap", "mean"] > 1e-12 and delta.at["recall_at_k", "mean"] > 1e-12
             and delta.at["precision_at_k", "mean"] >= -1e-12)
    missing = summary["unavailable_failure_mechanisms"]
    omitted = summary["omitted_artifacts"]
    lines = [
        "# EXP-010 · EXP-011 공정 영역별 이상탐지",
        "",
        "기존 AI4I 개발 자료의 외부 15개 fold를 사용했다. 목표는 공정 이상 후보 탐지이며 고장 라벨은 대리 평가 정답이다. "
        "A5 OCSVM 기준선은 StandardScaler를 적용한 수치형 특징 8개, RBF, nu=0.03, gamma=0.01이다. "
        "후보는 각 fold 점수 내림차순과 UID 오름차순으로 정했다.",
        "",
        "## 참고 문헌과 적용 조건",
        "",
        "- UCI는 합성 센서 변수, 제품 Type과 다섯 고장 플래그의 데이터 정의를 제공한다. RNF는 공정값과 독립적인 무작위 생성으로 설명한다. "
        "데이터 정의를 영역 가설에 참고했고 공식 생성 임계값이나 규칙을 모델 또는 라벨 복원에 사용하지 않았다. "
        "[UCI AI4I 2020](https://archive.ics.uci.edu/dataset/601/ai4i)",
        "- Matzka는 고장 정답으로 적합하는 배깅 트리·설명용 결정 트리와 표준화된 변수 이탈을 통한 설명을 비교했다. "
        "이 실험의 이탈 표시는 학습 분포를 기준으로 한 후보 진단이며 지도 분류 결과와 평가 조건이 다르다. "
        "[Matzka 2020](https://doi.org/10.1109/AI4I49448.2020.00023) "
        "[열람한 논문 사본](https://storage.googleapis.com/kaggle-forum-message-attachments/2301251/19249/Explainable_Artificial_Intelligence_for_Predictive_Maintenance_Applications.pdf)",
        "- ADBench는 여러 데이터셋에서 감독 수준과 이상 유형·오염을 나눠 비교한다. "
        "여기서는 동일한 개발 fold의 비지도 점수를 짝지어 비교하며 벤치마크의 순위를 이 공정에 일반화하지 않는다. "
        "[Han 외, ADBench 2022](https://arxiv.org/abs/2206.09426)",
        "- Su와 Tseng은 AI4I의 공학 기반 특징, 상호정보량, 불균형 처리와 표준화된 모델 비교를 연결했다. "
        "열·동력·마모 등의 변수 관계와 공통 비교 설계를 참고했다. 지도 분류 및 SMOTE 적용 결과는 직접 비교 대상에서 제외했다. "
        "[Su·Tseng 2026](https://doi.org/10.3390/s26165026)",
        "",
        "## EXP-010 확인된 추적정보와 진단 한계",
        "",
        f"허용 추적정보에서 확인되지 않은 개별 플래그는 {', '.join(missing) or '없음'}이다. "
        "단일 고장 대리 라벨과 라벨 불일치 표시는 관측됐지만, 불일치 표시만으로 개별 유형이나 복수 플래그 수를 알 수 없다. "
        "RNF의 무작위 생성 특성은 공식 자료에 설명된 데이터 설계이고, 이 실험으로 RNF 탐지 성능을 측정한 결과는 없다.",
        "",
        *([f"{name}은 생성하지 않았다. {why}" for name, why in omitted.items()]),
        "유형 라벨이 확보되면 해당 플래그만 양성으로 정의하고 다른 유형만 있는 관측은 음성에 포함한다. "
        "해당 유형의 양성이 없는 fold는 AP와 Recall을 미정의로 두고 유효 fold 수를 보고한다.",
        "",
        *_table(("Type", "개발 관측", "고장 대리 양성", "라벨 불일치"),
                 ((r.type, r.observations, r.machine_failure_proxy_positive, r.recorded_label_disagreement)
                  for r in distribution.itertuples())),
        "",
        "다음은 저장 점수의 5% 후보에서 계산한 고장 대리 라벨 진단이다. "
        "AE-01은 기존 세 초기화 점수의 관측별 평균을 사용했다. 점수 분포는 모델별 척도이므로 모델 간 절대값을 비교하지 않는다.",
        "",
        *_table(("모델", "fold당 양성", "탐지", "미탐", "AP", "Recall"),
                 ((name, f"{r.positives:.2f}", f"{r.tp:.2f}", f"{r.fn:.2f}", _n(r.ap), _n(r.recall_at_k))
                  for name, r in saved_proxy.iterrows())),
        "",
        "## EXP-011 영역 점수와 중첩 검증",
        "",
        "D1 열관리, D2 동력, D3 공구 마모, D4 기계적 부하, D5 회전·토크는 초기 공학 가설이다. "
        "속도와 토크는 영역에 중복되고 동력 및 토크×마모의 파생 관계도 겹친다. "
        "영역 평균의 동일 가중치가 원변수의 동일 가중치를 보장하지 않는다.",
        "",
        "강건 Z의 MAD가 0이면 학습 표준편차를 사용했다. 학습 상수는 동일 값 0, 다른 값 1로 처리했다. "
        "경험적 꼬리 확률은 학습 중앙값에서의 절대 편차 순서와 유한 표본 보정을 사용했다. "
        "Mahalanobis는 표준화한 학습 행렬에서 종속 축을 제거한 뒤 MCD 공분산을 적합했다. "
        "유효 차원이나 표본이 부족하거나 공분산이 수치적으로 특이하면 대각 강건 거리로 대체한다.",
        "",
        f"외부 fold의 MCD 대각 대체는 {summary['domain_mcd_diagonal_fallbacks']}건이었다. "
        "열관리의 온도차가 두 온도의 선형 조합이라는 점을 차원 축소에서 반영했다.",
        "",
        "고정 탐색에서는 각 영역의 OCSVM 점수로 G1 최대, G2 평균, G3 상위 두 영역 평균, "
        "G4 전체 OCSVM과 영역 평균을 1:1로 혼합했다. G0는 원래 OCSVM 점수다. "
        "중첩 단계는 외부 학습 내부에서 세 개의 무라벨 KFold를 만들고 별도 교차 적합으로 내부 학습 ECDF를 구성했다. "
        "외부 ECDF는 내부 3-fold의 OOF 점수로 고정했다. 고장 대리 라벨은 내부 설정 비교와 적합 이후 평가에서만 사용했다. "
        "EXP-010 진단이 설정 선택에 전달되지 않도록 별도 실행 단계로 분리했다.",
        "",
        "영역은 내부 평균 AP가 최고값과 0.001 이내인 방법 중 F2, AP 표준편차와 AP 순으로 선택했다. "
        "통합 방식은 내부 G0 대비 AP·Recall 개선 및 Precision 비악화를 먼저 요구했다. "
        "통과한 방식이 없으면 G0를 선택했다. 내부 설정별 기록은 selected_configurations.csv에 있다.",
        "",
        f"외부 fold에서 선택된 통합 방식은 {', '.join(f'{m} {n}회' for m, n in chosen.items())}였다.",
        "",
        *_table(("방식", *HEAD),
                 ((name, *(_n(means.at[name, m]) for m in VALUES)) for name in (*INTEGRATIONS, "NESTED"))),
        "",
        "영역별 단독 모델의 대리 라벨 AP는 다음과 같다. 단독 점수도 학습 ECDF로 통일했고 세부 Precision, Recall, FPR 및 비용은 CSV에 있다.",
        "",
        *_table(("영역", *METHODS),
                 ((d, *(_n(means.at[f"{d}_{m}", "ap"]) for m in METHODS)) for d in DOMAINS)),
        "",
        *_table(("영역", "내부 선택 방법과 외부 fold 수"),
                 ((d, ", ".join(f"{m.removeprefix(d + '_')} {int(n)}" for m, n in method_counts.loc[d].items()))
                  for d in DOMAINS)),
        "",
        "![영역별 AP와 통합 방식 비교](comparison.png)",
        "",
        "### 후보 예산과 동일 fold 차이",
        "",
        *_table(("후보 예산", "방식", "평균 후보", "Precision", "Recall", "FPR"),
                 ((f"{q:.0%}", m, f"{r.candidates:.0f}", _n(r.precision_at_k), _n(r.recall_at_k), _n(r.fpr))
                  for (q, m), r in exp11.loc[exp11.model.isin(["G0", "NESTED"])].groupby(
                      ["budget", "model"])[["candidates", "precision_at_k", "recall_at_k", "fpr"]].mean().iterrows())),
        "",
        *_table(("5% NESTED − G0", "평균 Δ", "표준편차", "seed 42 / 43 / 44 평균 Δ"),
                 ((m, _n(delta.at[m, "mean"], True), _n(delta.at[m, "std"]),
                   " / ".join(_n(seed.at[s, m], True) for s in (42, 43, 44)))
                  for m in ("ap", "precision_at_k", "recall_at_k", "fpr"))),
        "",
        *_table(("방식", "Type", "Recall", "FPR", "후보율"),
                 ((name, kind, *(_n(x) for x in r)) for (name, kind), r in by_type.iterrows())),
        "",
        "### 점수 보정, 보완성과 안정성",
        "",
        "다음 표는 고정 영역 OCSVM의 원점수 분위수와 학습 ECDF 범위 끝으로 매핑된 외부 비율의 fold 중앙값이다. "
        "작은 내부 적합과 전체 외부 학습 적합의 점수 척도가 다를 수 있으며 변환 양단의 동점은 UID 순서로 해소된다.",
        "",
        *_table(("영역", "학습 p05", "학습 p95", "외부 p05", "외부 p95", "ECDF=0", "ECDF=1"),
                 ((m, *(_n(x) for x in r)) for m, r in scale.iterrows())),
        "",
        *_table(("고정 영역 쌍", "Spearman", "후보 Jaccard", "좌/우 단독 대리 TP", "합집합 후보"),
                 ((f"{a}/{b}", _n(r.spearman), _n(r.jaccard),
                   f"{r.left_only_proxy_tp:.2f} / {r.right_only_proxy_tp:.2f}", f"{r.union_candidates:.1f}")
                  for (a, b), r in domain_pairs.iterrows())),
        "",
        "합집합은 후보 수가 늘어나는 보완성 진단이다. 재학습 비교는 동일한 외부 평가 행에 대해 "
        "외부 학습의 90% 부분집합을 공통 추출하고 기존 학습 ECDF를 고정한 경우다.",
        "",
        *_table(("방식", "평균 재학습 Jaccard", "표준편차"),
                 ((m, _n(r["mean"]), _n(r["std"])) for m, r in stability.iterrows())),
        "",
        "학습과 추론의 벽시계 시간은 fold_metrics.csv와 aggregate_metrics.csv에 기록했다. "
        "통합 시간은 구성 모델 비용의 합이며 ECDF 결합과 선택 탐색 시간은 포함하지 않는다. "
        "내부 탐색 비용은 selected_configurations.csv에 별도로 기록했다. 실행 시간은 동시 실행 환경에 따라 달라진다.",
        "",
        "### 채택 판단과 미검증 항목",
        "",
        ("중첩 결과가 동일 5% 예산의 평균 AP·Recall 개선과 Precision 비악화 조건을 충족했다."
         if meets else "중첩 결과가 동일 5% 예산의 평균 AP·Recall 개선과 Precision 비악화 조건을 모두 충족하지 못했다."),
        "운영 모델과 경보 설정은 기존 구성을 유지한다. 중첩 검증은 외부 fold의 직접적인 설정 선택을 차단하지만 "
        "같은 개발 자료의 반복 사용에 따른 선택 편향은 남는다. 반복 fold를 독립 표본으로 가정한 검정은 하지 않았다.",
        "",
        f"설명 CSV는 {len(explanations):,}개 OOF 관측의 점수와 높은 영역, 원 단위 공정값과 학습 중앙값·IQR 대비 이탈, "
        "G0 후보 판정 변경을 포함한다. 최고 영역은 G0가 선택됐을 때에도 진단용으로 기록했다. "
        "영역 점수나 후보 합의로 실제 고장 원인과 유형을 확정할 수 없다. 영역의 보완성이 독립 현장 데이터에서도 "
        "유지되는지와 기계적 중복을 줄일 때의 영향은 추가 검증이 필요하다.",
        "",
        f"허용 입력과 선행 산출물 {len(summary['input_and_reference_sha256'])}개의 해시가 일치했다. "
        f"보호 경로 열기 시도는 {summary['integrity']['protected_open_attempts']}건이었다.",
        "",
    ]
    return "\n".join(lines)
