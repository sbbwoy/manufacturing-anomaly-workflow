"""Paired development summaries and reporting for EXP-005/006."""
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd

from experiment_baseline_diagnostics import _metrics
from experiment_model_comparison import AE_GROUP, CONFIGS, DEFAULT, DEFAULT_GROUP, FIXED, METRICS, TUNED

FOLD_KEYS = ["seed", "fold"]
RUNTIME = "runtime_seconds"
TYPE_METRICS = ["recall_at_k", "fpr", "candidate_rate"]
NAMES = {DEFAULT: "OCSVM default", TUNED: "OCSVM tuned", "isolation_forest": "Isolation Forest",
         "lof": "LOF", "pca": "PCA", "ae01": "AE-01", "ae02": "AE-02 (reference)"}


def _kind(model):
    if model == TUNED:
        return "nested_tuned"
    if model == "ae02":
        return "label_reference"
    if model in FIXED:
        return "gamma_control"
    return "default_unsupervised"


def _paired(folds):
    def compare(group, reference, kind):
        wide = group.merge(reference, on=FOLD_KEYS, suffixes=("", "_reference"),
                           validate="many_to_one")
        logs = []
        for name in METRICS:
            logs.append(wide.assign(contrast=kind, metric=name, value=wide[name],
                                    reference=wide[name + "_reference"],
                                    delta=wide[name] - wide[name + "_reference"])[
                ["contrast", "variant", "model", *FOLD_KEYS, "variant_reference",
                 "model_reference", "metric", "value", "reference", "delta"]])
        return pd.concat(logs, ignore_index=True)

    baseline_pairs = [
        compare(folds, folds.loc[folds.variant.eq(variant) & folds.model.eq(DEFAULT)], "baseline")
        for variant in CONFIGS
    ]
    controls = folds.loc[folds.model.isin(FIXED)]
    feature_pairs = [
        compare(controls.loc[controls.variant.eq("A5") & controls.model.eq(model)],
                controls.loc[controls.variant.eq("A0") & controls.model.eq(model)],
                "type_removal_fixed_gamma")
        for model in FIXED
    ]
    gamma_pairs = [
        compare(controls.loc[controls.variant.eq(variant) & controls.model.eq(FIXED[1])],
                controls.loc[controls.variant.eq(variant) & controls.model.eq(FIXED[0])],
                "gamma_change_fixed_features")
        for variant in CONFIGS
    ]
    return pd.concat([*baseline_pairs, *feature_pairs, *gamma_pairs], ignore_index=True)


def summarize(tables):
    """Produce paired comparisons, per-Type OOF metrics, and fold-weighted summaries."""
    values = [*METRICS, RUNTIME]
    main = tables["fold_metrics"]
    folds = main.groupby(["variant", "model", *FOLD_KEYS], as_index=False)[values].mean()
    long = folds.melt(id_vars=["variant", "model", *FOLD_KEYS], value_vars=values,
                      var_name="metric", value_name="value")
    group_keys = ["variant", "model", "metric"]
    aggregate = long.groupby(group_keys).value.agg(["mean", "std", "count"]).reset_index()
    seed_means = (long.groupby([*group_keys, "seed"]).value.mean().unstack("seed")
                  .rename(columns=lambda seed: f"seed_{seed}_mean").reset_index())
    aggregate = aggregate.merge(seed_means, on=group_keys, validate="one_to_one")
    aggregate.insert(2, "comparison_group", aggregate.model.map(_kind))
    rows = []
    for (variant, model, seed, init, kind), data in tables["oof_scores"].groupby(
            ["variant", "model", "seed", "run_seed", "Type"]):
        outcome = _metrics(data["Machine failure"], data.score, data.candidate)
        rows.append({"variant": variant, "model": model, "seed": seed, "run_seed": init,
                     "type": kind, **{name: outcome[name] for name in ["rows", "positives", *TYPE_METRICS]}})
    types = pd.DataFrame(rows).rename(columns={"recall_at_k": "recall"})
    return {"aggregate_metrics": aggregate, "paired_deltas": _paired(folds), "type_metrics": types}


def _table(header, rows):
    return ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |",
            *("| " + " | ".join(map(str, row)) + " |" for row in rows)]


def write_plot(aggregate, output):
    """Render mean AP and fold standard deviations for the default and nested models."""
    chosen = aggregate.loc[aggregate.metric.eq("ap")].set_index(["variant", "model"])
    models = [*DEFAULT_GROUP, TUNED]
    y = np.arange(len(models))
    fig, ax = plt.subplots(figsize=(9.7, 4.9), layout="constrained")
    for variant, offset, color in zip(CONFIGS, (-0.13, 0.13), ("#245a82", "#bd572d"), strict=True):
        row = chosen.loc[variant].loc[models]
        ax.errorbar(row["mean"], y + offset, xerr=row["std"], fmt="o", color=color,
                    capsize=3, label=variant)
    ax.axhline(len(DEFAULT_GROUP) - 0.5, color="#c4ccd2")
    ax.set(yticks=y, yticklabels=[NAMES[m] for m in models],
           xlabel="AP against failure proxy label (fold mean ± SD)")
    ax.invert_yaxis()
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2, frameon=False)
    ax.grid(axis="x", color="#e6ebef")
    ax.spines[["top", "right"]].set_visible(False)
    try:
        fig.savefig(output, dpi=160)
    finally:
        plt.close(fig)


def render(summary, tables):
    """Render the observed results and limitations as Markdown."""
    metrics = tables["aggregate_metrics"].set_index(["variant", "model", "metric"])
    minmax = tables["fold_metrics"].groupby(["variant", "model"]).effective_gamma.agg(["min", "max"])
    fixed = summary["settings"]["fixed_gamma_a0"]
    shown = ("ap", "roc_auc", "precision_at_k", "recall_at_k", "f1", "f2", "fpr", "candidate_rate")
    label = ("AP", "ROC-AUC", "Precision@K", "Recall@K", "F1", "F2", "FPR", "후보율")

    def metric_row(variant, model):
        return [variant, NAMES.get(model, model), *(
            f"{metrics.at[(variant, model, m), 'mean']:.4f} ± {metrics.at[(variant, model, m), 'std']:.4f}"
            for m in shown)]

    pairs = tables["paired_deltas"]
    paired = pairs.loc[pairs.contrast.ne("baseline") & pairs.metric.isin(
        ["ap", "precision_at_k", "recall_at_k"])]
    contrast = paired.groupby(["contrast", "variant", "model", "variant_reference",
                               "model_reference", "metric"]).delta.agg(["mean", "std"])
    contrast = contrast.unstack("metric")
    tuned = tables["selected_parameters"]
    selected = tuned.groupby(["variant", "nu", "gamma"]).size()
    jaccard = tables["candidate_stability"].groupby(["variant", "model", "scheme"]).jaccard.agg(["mean", "std"])
    types = tables["type_metrics"].groupby(["variant", "model", "type"])[
        ["recall", "fpr", "candidate_rate"]].mean()
    types = types.loc[types.index.get_level_values("model").isin([*DEFAULT_GROUP, TUNED])]
    leaders = {variant: max(DEFAULT_GROUP, key=lambda model: metrics.at[(variant, model, "ap"), "mean"])
               for variant in CONFIGS}
    lines = [
        "# EXP-005 · EXP-006 비지도 모델 비교",
        "",
        "## 재현 및 평가 설계",
        "",
        "EXP-001의 저장된 15개 외부 fold에서 A0(11개 특징)와 A5(수치 8개 특징)를 평가했다. "
        "수치에는 StandardScaler를 적용했고, 모든 적합은 해당 학습 구간에서 수행했다. "
        "평가 fold마다 1,600건 중 정확히 80건을 점수 내림차순과 UID 오름차순으로 골랐다. "
        "AP 등 분류 지표의 정답은 관측의 고장 대리 라벨이다. "
        "각 지표의 표준편차는 외부 15개 fold의 표본 표준편차다.",
        "",
        f"EXP-003/004 기준선과 후보 및 지표가 일치했다. 최대 절대 OOF 점수 차이는 "
        f"A0 {summary['baseline_max_abs_oof_score_difference']['A0']:.2e}, "
        f"A5 {summary['baseline_max_abs_oof_score_difference']['A5']:.2e}였다. "
        f"허용 입력 및 선행 산출물 {len(summary['input_and_reference_sha256'])}개의 해시가 유지됐다. "
        f"실험의 보호 경로 열기와 실험 실패는 각각 {summary['integrity']['protected_open_attempts']}건, "
        f"{len(summary['failures'])}건이었다.",
        "",
        "## EXP-005 OCSVM 고정 gamma 대조와 중첩 탐색",
        "",
        f"첫 A0 저장 fold(seed 42, fold 1)의 실제 gamma {fixed:.17g}와 0.125를 "
        "A0·A5 각각에 고정했다. 대조에서는 nu=0.05였다. 표의 값은 같은 fold의 차이 평균 ± 표본 표준편차다.",
        "",
        *_table(("대조", "설정", "기준", "Δ AP", "Δ Precision@K", "Δ Recall@K"),
                 ((kind, f"{variant}/{model}", f"{ref_variant}/{ref_model}", *(
                     f"{row[('mean', m)]:+.4f} ± {row[('std', m)]:.4f}"
                     for m in ("ap", "precision_at_k", "recall_at_k")))
                  for (kind, variant, model, ref_variant, ref_model), row in contrast.iterrows())),
        "",
        "내부 3-fold에서 전처리기를 독립 적합하고 RBF 설정 28개를 비교했다. 최고 내부 평균 AP와 "
        "0.001 이내인 설정 중 평균 F2가 높은 설정을 선택했다. 동률은 AP 표준편차가 작은 설정, AP가 높은 설정, "
        "그리드 순으로 구분했다. AP·F2 선정에는 내부 검증 라벨만 사용했다. "
        f"내부 모델 적합은 총 {summary['nested_total_fits']:,}회였다. "
        "설정별 내부 지표, 실제 gamma, fit·score 시간과 공유 전처리 시간은 tuning_results.csv에 기록했다. "
        "외부 fold별 탐색 시간과 최종 gamma는 selected_parameters.csv에 있다.",
        "",
        *_table(("특징", "선택 nu", "선택 gamma", "외부 fold 수"),
                 ((*values, int(count)) for values, count in selected.items())),
        "",
        "## EXP-006 기본 비지도 모델",
        "",
        "Isolation Forest는 트리 200개와 seed 42, LOF는 novelty=True와 이웃 20개, PCA는 설명분산 "
        "0.95를 사용했다. AE-01은 조기 종료용 분할을 학습 fold에서 라벨 없이 만들고, 선택한 epoch 수만큼 전체 "
        "외부 학습 fold에서 처음부터 재적합했다. AE 지표는 초기화 seed 42, 43, 44 결과를 fold 안에서 먼저 평균했다.",
        "",
        *_table(("특징", "모델", *label),
                 (metric_row(variant, model) for variant in CONFIGS for model in DEFAULT_GROUP)),
        "",
        "기본 비지도 비교에서 평균 AP가 가장 높았던 모델은 "
        + ", ".join(f"{variant} {NAMES[model]}" for variant, model in leaders.items()) + "였다.",
        "",
        "### 튜닝 모델과 라벨 사용 참고군",
        "",
        "중첩 튜닝 OCSVM은 기본 모델 순위와 별도로 비교했다. AE-02는 고장 대리 라벨이 0인 외부 학습 "
        "관측만 사용했으며, 전처리도 해당 부분집합에 맞췄다. AE-02는 참고군이다.",
        "",
        *_table(("특징", "모델", *label),
                 (metric_row(v, m) for v in CONFIGS for m in (TUNED, AE_GROUP[1]))),
        "",
        "![기본 모델과 중첩 튜닝 OCSVM의 AP 비교](comparison.png)",
        "",
        "각 모델의 fold별 차이는 A0 기본 OCSVM과 A5 기본 OCSVM에 대해 모두 계산했다. "
        "탐색 제외 모델 시간은 전처리·적합·추론으로 나눴으며, AE 적합 시간에는 내부 검증과 최종 재적합이 포함된다. "
        "실행 시간은 병렬 환경의 벽시계 측정값으로 작업 경쟁과 호스트 일시 정지를 포함할 수 있다. "
        "표준편차는 기술 통계이며 반복 fold의 독립성을 가정한 검정은 수행하지 않았다.",
        "",
        "### Type별 OOF 성능",
        "",
        "아래 값은 seed와 모델 초기화별 OOF 집계를 평균한 값이다. 고정 gamma 대조와 AE-02도 type_metrics.csv에 있다.",
        "",
        *_table(("특징", "모델", "Type", "Recall", "FPR", "후보율"),
                 ((variant, NAMES.get(model, model), kind, *(f"{metric:.4f}" for metric in row))
                  for (variant, model, kind), row in types.iterrows())),
        "",
        "### 동일 평가 fold에서 후보 안정성",
        "",
        "Isolation Forest와 AE는 고정 학습 모집단에서 seed를 바꿨다. 결정론적 모델은 90% 학습 부분집합을 "
        "세 번 추출하고 전처리부터 재적합했다. 튜닝 OCSVM에는 해당 outer fold의 선택 설정을 유지했다. "
        "모든 비교의 평가 행은 동일하며 두 재학습 방식의 Jaccard는 각 방식의 변동을 측정한다.",
        "",
        *_table(("특징", "모델", "재학습 방법", "평균 Jaccard ± 표준편차"),
                 ((variant, NAMES.get(model, model), scheme, f"{row['mean']:.4f} ± {row['std']:.4f}")
                  for (variant, model, scheme), row in jaccard.iterrows())),
        "",
        "### 실제 gamma 및 해석 한계",
        "",
        *_table(("특징", "OCSVM", "실제 gamma 최소", "실제 gamma 최대"),
                 ((variant, NAMES.get(model, model), f"{row['min']:.10g}", f"{row['max']:.10g}")
                  for (variant, model), row in minmax.dropna().iterrows())),
        "",
        "고정 gamma 대조에서 관측된 Type 제거 효과와 동일 특징에서 관측된 gamma 변경 효과는 위 paired 차이에 "
        "기록했다. 두 효과가 독립 운전 구간에서도 재현되는지는 추가 검증이 필요하다. AE 변수별 제곱오차는 "
        "스케일된 특징 공간에서 계산했고 기여 비율은 관측별 제곱오차 합으로 나눴다. 복원 오차의 크기로 "
        "물리적 고장 원인을 확정할 수 없다. 운영 모델과 경보 설정은 기존 구성을 유지한다.",
        "",
    ]
    return "\n".join(lines)
