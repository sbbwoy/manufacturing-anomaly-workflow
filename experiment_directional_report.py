"""EXP-014 comparative diagnostics and publication."""
import json
import platform
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from experiment_directional_evaluation import EXPECTED, METRICS
from experiment_domain_report import _table

VALUES = ["ap","precision_at_k","recall_at_k","fpr"]


def publish(stage,tables,before,root):
    """Verify reference metrics and generate the development-only report."""
    fold = tables["fold_metrics"]
    primary = fold[fold.budget.eq(.05)]
    means = primary.groupby("model")[VALUES].mean()
    for model, expected in EXPECTED.items():
        if abs(means.loc[model,"ap"]-expected)>.00005:
            raise ValueError(f"Reference mismatch {model}")
    selected = tables["selected_configurations"]
    counts = selected[selected.selected].model.value_counts().to_dict()
    if sum(counts.values())!=15:
        raise ValueError("Expected 15 selections")
    for name,prefix in [("directional_combinations","T"),("integration_metrics","M"),
                        ("kde_metrics","K"),("extended_if_metrics",("IF:","EIF:")),
                        ("robust_training_metrics","R")]:
        tables[name] = fold.loc[fold.model.str.startswith(prefix)].copy()
    diag = tables["bandwidth_diagnostics"]
    tables["robust_training_metrics"] = pd.concat([
        tables["robust_training_metrics"].assign(section="evaluation"),
        diag[diag.model.notna()].assign(section="training_distribution")],ignore_index=True)
    tables["bandwidth_diagnostics"] = diag[diag.model.isna()].dropna(axis=1,how="all")
    tables["aggregate_metrics"] = fold.groupby(["model","budget"])[[*METRICS,"seconds"]].agg(
        ["mean","std"]).pipe(lambda d:d.set_axis(["_".join(c) for c in d],axis=1)).reset_index()
    types = tables.pop("types")
    tables["fold_metrics"] = pd.concat([fold.assign(Type="overall"),types],ignore_index=True)
    for name,table in tables.items():
        table.to_csv(stage/(name+".csv"),index=False,float_format="%.15g")
    summary = dict(python=platform.python_version(),seeds=[42,43,44],outer=15,inner=3,
                   protected_open_attempts=0,sha256_preserved=True,
                   input_sha256={str(p.relative_to(root)):h for p,h in before.items()},
                   selection_counts=counts,nested=means.loc["NESTED"].to_dict(),
                   selection="Inner failure proxy mean AP, Recall, Precision, AP SD; fixed IF/EIF controls",
                   decision="retain existing operations")
    (stage/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    names = [*EXPECTED,"T0","T1","T2","T3","NESTED"]
    kde = means[means.index.str.startswith("K")]
    fig,ax = plt.subplots(figsize=(9,5))
    for code in ("K1","K2","K3"):
        for rule in ("Scott","Silverman"):
            data = kde.loc[kde.index.str.startswith(f"{code}:D4:{rule}:")]
            if len(data):
                ax.plot([float(i.split(":")[-1]) for i in data.index],data.ap,"o-",label=code+" "+rule)
    ax.axhline(means.loc["M0","ap"],ls="--",label="Empirical D4",color="grey")
    ax.set(xlabel="Bandwidth multiplier",ylabel="Mean AP",title="D4 density and marginal tail scores")
    ax.legend(fontsize=8,bbox_to_anchor=(1,1))
    fig.tight_layout()
    fig.savefig(stage/"density_comparison.png")
    plt.close(fig)
    ax = means.loc[names,VALUES[:3]].plot.barh(figsize=(9,6))
    ax.legend(bbox_to_anchor=(1,1))
    ax.figure.tight_layout()
    ax.figure.savefig(stage/"comparison.png")
    plt.close(ax.figure)

    def show(data):
        return _table(("모델",*data.columns),[(str(k),*[f"{v:.4f}" for v in row]) for k,row in data.iterrows()])

    winners = [means.loc[means.index.str.startswith(prefix),"ap"].idxmax() for prefix in ("M","K","R")]
    groups = types[types.budget.eq(.05)&types.model.isin(["NESTED","B4","B5"])]
    stable = tables["candidate_stability"].groupby("model")[["jaccard"]].mean()
    forest = means.loc[means.index.str.startswith(("IF:","EIF:"))]
    overlap = tables["model_complementarity"].groupby(["left","right"])[
        ["spearman","jaccard","left_only_positive","right_only_positive"]].mean()
    bandwidth = tables["bandwidth_diagnostics"].groupby("feature")[["unique_train","mass_below_zero","bandwidth_over_iqr"]].mean()
    best_ap = means.ap.idxmax()
    best_recall = means.recall_at_k.idxmax()
    summary_rows = groups.groupby(["model","Type"])[["recall_at_k","fpr","candidate_rate"]].mean()
    exclusions = tables["excluded_training_rows"].groupby(["model","Type"]).size().unstack(fill_value=0)
    budgets = fold.loc[fold.model.isin(["B4","B5","NESTED"])].groupby(["model","budget"])[VALUES[1:]].mean()
    costs = primary[primary.model.isin([*names,*winners,*forest.index])].groupby("model")[["seconds"]].mean().dropna()
    lines = ["# EXP-014 방향성 꼬리와 강건 학습","",
        "AI4I Train·Validation의 기존 15개 외부 fold에서 대리 고장 라벨로 평가했다. 5%는 fold당 80건이며 동점은 UID 오름차순이다. "
        "내부 3-fold 대리 라벨 평균 AP, Recall, Precision, AP 표준편차 순으로 설정을 선택했다. 모형 적합과 제외에는 공정 특징만 사용했다.",
        "","## 동일 예산 결과","",*show(means.loc[list(dict.fromkeys(names+winners))]),"",
        "B0~B6은 저장 OOF 기준이다. B3·B4·B5 및 개별 후보의 외부 성능은 탐색 결과다. "
        "B5와 M0은 기존 D4 중앙값 절대 이탈 꼬리 점수로 같다. B4는 기존 70대30 조합이다. "
        "T1은 EXP-013에서 얻은 후속 가설이다. 외부 평가 전에 정한 전체 후보를 내부에서 비교했다. "
        "같은 내부 점수 벡터는 첫 구성만 남기고 세 fold 모두 유효한 설정으로 제한했다.",
        "", *show(budgets), "", "선택 횟수는 "+str(counts)+"이다.", "",
        *show(tables["paired_deltas"].query("model == 'NESTED' and budget == 0.05").groupby("reference")[VALUES].mean()),"",
        "## 상호 보완성과 품종별 결과","",*show(overlap),"",
        "상관이 높고 단독 양성이 적은 신호의 중복 가능성은 가설이다. M1~M5는 각각 동력, 온도차, 동력과 온도차, 속도, 마모를 M0에 추가한다. "
        "Max와 상위 두 점수 평균, D4 70%와 나머지 30% 균등 배분의 가중 최대·평균을 비교했다. 모두 동일한 유한 표본 꼬리 음의 로그 척도다.",
        "",*show(groups.groupby(["model","Type"])[["recall_at_k","fpr","candidate_rate"]].mean()),"",
        "## KDE와 강건 학습","",*show(bandwidth.dropna()),"",
        "K0은 경험적 이탈, K1은 낮은 밀도, K2·K3은 양측·방향성 누적 꼬리 희소성을 측정한다. D4 K1은 대각 대역폭의 결합 밀도, "
        "K2·K3은 주변 CDF 꼬리 점수의 최대다. Torque·동력 양측, 부하 상측, 온도차 하측을 사용했다. "
        "Scott과 Silverman의 2차원 계수는 동일하다. 작은 꼬리는 로그 공간에서 계산했다. "
        "반복값의 과평활 가능성과 비음수 특징의 0 미만 질량은 대역폭별로 기록했다. 온도차는 부호가 가능하다.",
        "",*show(means[means.index.str.startswith("R")]),"",
        "R0~R3은 전체 및 내부 미학습 점수 상위 1·3·5%를 한 번 제외해 재적합했다. SVM은 dual 합으로 정규화했다. "
        "제외 UID와 등급·원값은 excluded_training_rows.csv에 있다. 희소 정상 운전점이 제거될 수 있고 실제 이상 여부는 미검증이다.",
        "","## 고정 포리스트 비교","",*show(forest),"",
        "기존 IF와 원저자 EIF에 학습 표준화, 200개 트리, 256개 표본, seed 42를 적용했다. 최대 확장 차수는 d−1이다. "
        "두 모델은 별도 고정 비교군이다. Python 3.14에서 원저자 소스의 합성·실제 실행을 확인했다. "
        "[NCSA/UIUC 소스와 허용 라이선스](https://github.com/sahandha/eif/tree/5363acde955e43b5728151443b900585c363fafe)의 "
        "eif_old.py와 version.py를 별도 PYTHONPATH에 두고 새 출력 경로에서 python experiment_directional_robust.py --jobs 7을 실행한다.",
        "","제외 관측은 반복 fold에서 중복 집계한 횟수다.","",*show(exclusions),"",
        "## 안정성과 판단","",*show(costs),"",
        f"외부 탐색 최고 AP는 {best_ap}의 {means.loc[best_ap,'ap']:.4f}, 최고 Recall은 {best_recall}의 {means.loc[best_recall,'recall_at_k']:.4f}다. "
        f"중첩 모델의 B4 대비 Type H Recall 차이는 {summary_rows.loc[('NESTED','H'),'recall_at_k']-summary_rows.loc[('B4','H'),'recall_at_k']:+.4f}다. "
        "후속 독립 검증에서는 단순 D4와 기존 B4를 기준으로 중첩 절차의 검토량별 성능을 다시 비교한다.","",*show(stable),"",
        "선택 설정을 고정하고 같은 평가 집합에서 90% 재학습 후보를 비교했다. seconds는 공유 계산을 포함한 초 단위 측정값이며 합산할 수 없다. "
        "기존 개발 자료를 반복 사용한 선택 편향이 남는다. 공정 이탈과 실제 원인 간 인과관계 및 독립 현장 성능은 미검증이다. 운영 구성을 유지한다.",""]
    (stage/"report.md").write_text("\n".join(lines),encoding="utf-8")