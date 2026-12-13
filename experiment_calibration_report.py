"""Report measured concentration causes before candidate metrics."""
import numpy as np

import experiment_calibration_models as cal
from experiment_calibration_evaluation import A5, OLD, CONTROL, CALIBRATED, TUNED, COMBINED, D4, CENTER, POLICIES
from experiment_calibration_plots import write_plots as write_plots

LABELS = {A5: "A5 OCSVM", OLD: "EXP-011 NESTED", CONTROL: "동결 Q0/G3", CALIBRATED: "보정만",
          TUNED: "튜닝만", COMBINED: "보정 + 튜닝", D4: "D4 경험적 꼬리", CENTER: "D4 중심"}
VALUES = ("ap", "precision_at_k", "recall_at_k", "f2", "fpr", "candidate_rate")


def _n(x, signed=False):
    return format(x, "+.4f" if signed else ".4f") if np.isfinite(x) else "미정의"


def _table(header, rows):
    return ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |",
            *("| " + " | ".join(map(str, row)) + " |" for row in rows)]


def render(summary, tables):
    """Report H1–H5 and C1–C4 before external comparisons."""
    diag = tables["score_scale_diagnostics"]
    full = diag.loc[diag["size"].eq("full")].groupby(["domain", "reference_regime"])[
        ["mapped_zero", "below_reference", "equals_reference_min", "fit_outside_boundary",
         "held_outside_boundary", "raw_median", "ecdf_tie_rate"]].mean()
    fit_size = diag.loc[diag.reference_regime.eq("matched")].groupby(["domain", "size"])[
        ["n_train", "raw_median", "raw_p95", "raw_std", "mapped_zero", "support_rate"]].mean()
    density = tables["feature_density_diagnostics"]
    pairs = density.loc[density.quantity.isin(["center_distance", "knn_kth_distance"])]
    pairs = pairs.groupby(["domain", "quantity", "scope"])[["median", "at_or_below_fit_median"]].mean()
    group = tables["score_distribution"]
    group = group.loc[group.contrast.eq("C4_observed_groups") & group.score_kind.eq("anomaly")]
    group = group.groupby(["domain", "population"])["median"].mean()
    matched = full.xs("matched", level="reference_regime")
    half = full.xs("half_size_reference", level="reference_regime")
    self_ref = full.xs("fit_in_sample", level="reference_regime")
    diag_stab = tables["candidate_stability"].loc[lambda x: x.scheme.eq("C3_same_size_sample_composition")]
    diag_stab = diag_stab.groupby(["model", "size"]).jaccard.mean()
    cal_rows = tables["calibration_metrics"].loc[lambda x: x.budget.eq(.05)]
    comp = cal_rows.loc[cal_rows.component.isin(cal.DOMAINS)].groupby("calibration")[
        ["spearman_vs_raw", "top5_jaccard_vs_raw", "mapped_zero", "mapped_one",
         "mapped_tie_rate", "fixed_candidate_rate", "raw_ap", "ap"]].mean().loc[list(cal.METHODS)]
    integrated = cal_rows.loc[cal_rows.component.str.match(r"G[1-4]$")]
    integrated = integrated.groupby(["calibration", "component"])["ap"].mean().unstack().loc[list(cal.METHODS)]
    grid = tables["tuning_results"]
    selected = grid.loc[grid.selected]
    selected = selected.groupby(["domain", "nu", "gamma"]).size() / 3
    grid_scale = grid.groupby("domain")[["support_rate", "eval_outside_boundary", "mapped_zero"]].agg(["min", "max"])
    fold = tables["fold_metrics"]
    five = fold.loc[fold.scope.eq("overall") & fold.budget.eq(.05)].groupby("model")[list(VALUES)].mean().loc[list(POLICIES)]
    budget = fold.loc[fold.scope.eq("overall") & fold.model.isin([A5, OLD, COMBINED, D4, CENTER])]
    budget = budget.groupby(["model", "budget"])[["precision_at_k", "recall_at_k"]].mean()
    typed = fold.loc[fold.scope.eq("type") & fold.budget.eq(.05) & fold.model.isin([A5, OLD, COMBINED, D4, CENTER])]
    typed = typed.groupby(["model", "type"])[["recall_at_k", "fpr", "candidate_rate"]].mean()
    deltas = tables["paired_deltas"].loc[lambda x: x.budget.eq(.05) & x.model.eq(COMBINED)
                                       & x.reference.isin([OLD, CONTROL])]
    deltas = deltas.groupby(["reference", "metric"]).delta.agg(["mean", "std"])
    stable = tables["candidate_stability"].loc[lambda x: ~x.scheme.str.startswith("C3")]
    stable = stable.groupby("model").jaccard.mean()
    passed = [name for name in (CALIBRATED, TUNED, COMBINED, D4, CENTER)
              if (five.at[name, "ap"] > five.at[OLD, "ap"]
                  and five.at[name, "recall_at_k"] > five.at[OLD, "recall_at_k"]
                  and five.at[name, "precision_at_k"] >= five.at[OLD, "precision_at_k"])]
    lines = [
        "# EXP-012 점수 집중 진단, 보정과 OCSVM 설정",
        "",
        "## 원인 진단 결과",
        "",
        "저장된 외부 15개 fold와 EXP-011의 내부 3-fold, D1–D5를 사용했다. "
        "C1–C4의 비교는 외부 학습 범위에서 라벨 없이 나눈 공통 미학습 진단 집합으로 진행했다. "
        "진단에는 학습 70%, 보정 15%, 공통 미학습 15%를 사용했다. "
        "공정 이상 후보가 목표이며 고장 라벨은 설정 선택과 사후 평가의 대리 지표다.",
        "",
        "### H1·H2 특징 공간의 밀집도와 중심 이동",
        "",
        "훈련 중심과 훈련 이웃 분포를 동일 기준으로 사용했다. k-NN 학습 거리는 조회 행 자체를 제외했다. "
        "중앙값은 먼저 fold 안에서 산정한 뒤 평균했다. 실제 정상 정답이 없으므로 아래 밀집도는 관측 공간의 특성이다. "
        "미학습 거리와 비교해 관측 분포 중심 이동을 검토할 수 있다.",
        "",
        *_table(("영역", "중심 거리 학습 / 미학습", "10-NN 학습 / 미학습",
                 "미학습 중심 거리 ≤ 학습 중앙값", "미학습 10-NN ≤ 학습 중앙값"),
                 ((d, f"{_n(pairs.at[(d, 'center_distance', 'fit'), 'median'])} / "
                      f"{_n(pairs.at[(d, 'center_distance', 'diagnostic'), 'median'])}",
                      f"{_n(pairs.at[(d, 'knn_kth_distance', 'fit'), 'median'])} / "
                      f"{_n(pairs.at[(d, 'knn_kth_distance', 'diagnostic'), 'median'])}",
                      _n(pairs.at[(d, 'center_distance', 'diagnostic'), 'at_or_below_fit_median']),
                      _n(pairs.at[(d, 'knn_kth_distance', 'diagnostic'), 'at_or_below_fit_median']))
                  for d in cal.DOMAINS)),
        "",
        "C4는 같은 전체 크기 모델의 진단 점수를 Type과 대리 라벨별로 나눴다. "
        "고장 라벨 0인 집단에도 미확인 이상이 포함될 수 있다. 주요 변수의 원 단위 분위수와 IQR은 밀집도 CSV에 있다.",
        "",
        *_table(("영역", "Type H / L / M 원점수 중앙값", "대리 라벨 0 / 1 원점수 중앙값"),
                 ((d, " / ".join(_n(group.get((d, f"Type={kind}"), np.nan)) for kind in "HLM"),
                   " / ".join(_n(group.get((d, f"Machine failure={y}"), np.nan)) for y in (0, 1)))
                  for d in cal.DOMAINS)),
        "",
        "### H3 학습 크기와 점수 척도",
        "",
        "C2는 같은 진단·보정 행을 두고 재현 가능한 중첩 학습 부분집합으로 비교했다. "
        "아래 원점수는 경계 함수의 음수이며 큰 값이 더 이상이다. C3는 같은 크기에서 세 표본 구성을 바꿨다.",
        "",
        *_table(("영역", "학습 크기", "학습 행", "원점수 중앙값", "p95", "지원벡터 비율", "ECDF=0"),
                 ((d, size, f"{r.n_train:.0f}", _n(r.raw_median), _n(r.raw_p95),
                   _n(r.support_rate), _n(r.mapped_zero))
                  for (d, size), r in fit_size.iterrows())),
        "",
        *_table(("영역", "C3 1/2 Jaccard", "C3 2/3 Jaccard", "같은 모델 기준 0", "작은 모델 기준 0"),
                 ((d, _n(diag_stab.at[d, "half"]), _n(diag_stab.at[d, "two_thirds"]),
                   _n(matched.at[d, "mapped_zero"]), _n(half.at[d, "mapped_zero"])) for d in cal.DOMAINS)),
        "",
        "이 비교에서 기준분포를 바꿀 때 평가 점수와 평가 행은 동일하다. "
        "따라서 0의 변화는 관측이 갑자기 정상에 가까워진 결과로 해석할 수 없다.",
        "",
        "### H4 ECDF 기준 범위와 동점",
        "",
        *_table(("영역", "보정 기준 최솟값 미만", "최솟값과 동일", "중간순위 ECDF=0",
                 "학습 자기점수 기준 ECDF=0", "보정 ECDF 동점 행 비율"),
                 ((d, _n(r.below_reference), _n(r.equals_reference_min), _n(r.mapped_zero),
                   _n(self_ref.at[d, "mapped_zero"]), _n(r.ecdf_tie_rate)) for d, r in matched.iterrows())),
        "",
        "중간순위 ECDF는 기준 최솟값보다 작은 점수를 0으로 압축한다. "
        "최솟값과 같은 값은 관측 빈도만큼 양의 중간순위를 받는다. "
        "Q1의 단부 보간은 다를 수 있고 Q4의 정확한 0은 중심값이다. "
        "동점 행 비율은 동점을 이루는 값에 속한 관측의 비율이며 후보 동점은 UID 오름차순으로 결정했다.",
        "",
        "### H5 OCSVM 파라미터와 경계",
        "",
        "결정 경계 밖은 decision_function이 음수인 관측이다. "
        "C1은 같은 모델로 적합 관측과 미학습 관측을 비교했다. "
        "score_samples와 decision_function에 offset을 더한 값의 최대 절대차는 "
        f"{diag.offset_identity_max_error.max():.2e}였다. 단위 가중치에서 dual 합과 nu×n의 "
        f"최대 절대차는 {diag.dual_identity_abs_error.max():.2e}였다. "
        "두 나눗셈은 수치적으로 동일해 Q3에서 dual 합 기준 하나만 계산했다. "
        "나눗셈 후에도 모델별 경계와 offset이 바뀔 수 있다.",
        "",
        *_table(("영역", "같은 모델 경계 밖 적합 / 미학습", "그리드 지원벡터 비율 범위",
                 "그리드 미학습 경계 밖 비율 범위", "그리드 Q2=0 범위"),
                 ((d, f"{_n(matched.at[d, 'fit_outside_boundary'])} / {_n(matched.at[d, 'held_outside_boundary'])}",
                   *(f"{_n(grid_scale.at[d, (m, 'min')])} ~ {_n(grid_scale.at[d, (m, 'max')])}"
                     for m in ("support_rate", "eval_outside_boundary", "mapped_zero")))
                  for d in cal.DOMAINS)),
        "",
        "![동일 미학습 집합에서 점수 기준분포의 영향](score_distribution.png)",
        "",
        "![학습 데이터만 사용한 대표 fold의 OCSVM 경계](decision_boundaries.png)",
        "",
        "경계 그림은 seed 42, fold 1의 학습 데이터 범위에서 계산했다. "
        "D2·D3의 세로 점선은 1차원 수치 격자에서 찾은 영점 근사이고, D4·D5의 점은 학습 지원벡터다. "
        "D1은 속도를 학습 중앙값으로 고정하고 공기 온도와 온도차가 물리적으로 일치하도록 공정 온도를 계산한 조건부 단면이다. "
        "전체 4차원 경계와는 다르다.",
        "",
        "## 분위수 변환과 중첩 성능",
        "",
        "Q0은 내부 OOF ECDF, Q1은 같은 OOF 기준의 uniform QuantileTransformer, Q3은 dual 합 정규화 후 OOF ECDF, Q4는 OOF 강건 Z다. "
        "Q2는 적합용·보정용 학습 행을 분리하고 보정과 평가 점수를 같은 모델로 계산했다. "
        "Q1_split과 Q4_split도 Q2와 같은 적합·보정 행과 모델을 사용했다. 보정 뒤 모델은 재적합하지 않았다.",
        "",
        *_table(("보정", "원 AP", "변환 AP", "Spearman", "5% 후보 Jaccard", "0 비율", "1 비율", "동점 비율", "고정 임계값 후보율"),
                 ((m, *(_n(r[c]) for c in ("raw_ap", "ap", "spearman_vs_raw", "top5_jaccard_vs_raw",
                                            "mapped_zero", "mapped_one", "mapped_tie_rate", "fixed_candidate_rate")))
                  for m, r in comp.iterrows())),
        "",
        "위 표는 5개 영역의 15-fold 평균이다. AP와 순위는 원점수와 변환 점수를 같은 적합 코호트 안에서 짝지었다. "
        "고정 임계값은 학습 기준분포의 상위 5% 경계 이상이며 평가 후보 수는 변동한다.",
        "",
        *_table(("보정", *cal.INTEGRATIONS),
                 ((m, *(_n(r[g]) for g in cal.INTEGRATIONS)) for m, r in integrated.iterrows())),
        "",
        "![파라미터를 고정한 보정 비교](calibration_comparison.png)",
        "",
        "먼저 동결된 OCSVM과 G3에서 내부 보정 전략을 선정했다. 이어 각 영역의 32개 nu·gamma 조합을 "
        "같은 내부 미학습 Q2 보정 방식에서 비교했다. 그리드 안정성 계산에 사용한 공통 진단 행은 모든 그리드 적합에서 제외했다. "
        "동일 예산의 외부 비교에서는 동결 Q0/G3, 보정만, Q0 고정 튜닝만, 두 설정 결합을 분리했다.",
        "",
        f"보정 선택 횟수는 {', '.join(f'{m} {n}회' for m, n in summary['calibration_selection_counts'].items())}였다. "
        f"내부 그리드 적합은 {summary['grid_model_fits']:,}회였다.",
        "",
        *_table(("영역", "nu", "gamma", "선택 외부 fold 수"),
                 ((d, nu, gamma, int(count)) for (d, nu, gamma), count in selected.items())),
        "",
        *_table(("모델", "AP", "Precision", "Recall", "F2", "FPR", "후보율", "재학습 Jaccard"),
                 ((LABELS[m], *(_n(r[k]) for k in VALUES), _n(stable.get(m, np.nan)))
                  for m, r in five.iterrows())),
        "",
        "D4 중심은 기존 D4 경험적 꼬리 ECDF 70%와 결합 G3 30%의 사전 고정 혼합이다. "
        "D4 단독 결과는 EXP-011에서 발견된 탐색적 비교군이며 같은 개발 자료를 다시 평가했다. "
        "재학습 안정성은 동일 평가 행에서 공통 90% 표본으로 비교했다. 전체 학습 ECDF는 고정하고 "
        "분할 보정에서는 각 재적합 모델의 별도 보정 점수를 다시 산정했다. EXP-011 NESTED는 기존 재학습 결과를 재사용했다.",
        "",
        *_table(("결합 모델 paired 기준", "AP Δ", "Precision Δ", "Recall Δ", "F2 Δ", "FPR Δ"),
                 ((LABELS[r], *(_n(deltas.at[(r, m), "mean"], True) for m in VALUES[:5]))
                  for r in (OLD, CONTROL))),
        "",
        *_table(("모델", "Type", "Recall", "FPR", "후보율"),
                 ((LABELS[m], kind, *(_n(x) for x in row)) for (m, kind), row in typed.iterrows())),
        "",
        *_table(("모델", "보조 예산", "Precision", "Recall"),
                 ((LABELS[m], f"{b:.0%}", _n(r.precision_at_k), _n(r.recall_at_k))
                  for (m, b), r in budget.iterrows() if b != .05)),
        "",
        "## 채택 판단과 한계",
        "",
        (("EXP-011 NESTED 대비 평균 AP·Recall이 개선되고 Precision이 낮아지지 않은 비교군은 "
          + ", ".join(LABELS[m] for m in passed) + "이다.") if passed else
         "EXP-011 NESTED 대비 평균 AP·Recall 개선과 Precision 비악화를 모두 충족한 비교군은 없었다."),
        "점수의 0점 비율 감소를 채택 조건으로 사용하지 않았다. 기준 분포를 맞춘 진단은 척도 불일치를 검증하지만 "
        "실제 정상의 밀집 여부나 현장 데이터에서의 원인까지 확정하지 않는다. 외부 fold는 동일 개발 자료에서 반복된 "
        "평가이며 새 설비·공정에 대한 독립 검증은 남아 있다. 운영 모델과 경보 설정은 유지한다.",
        "",
        f"허용 입력 및 선행 결과 {len(summary['input_and_reference_sha256'])}개의 SHA-256이 유지됐다. "
        f"보호 경로 열기 시도는 {summary['integrity']['protected_open_attempts']}건이었다.",
        "",
    ]
    return "\n".join(lines)
