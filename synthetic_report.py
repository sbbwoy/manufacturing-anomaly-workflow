"""EXP-017 reporting from already joined metrics only."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from experiment_domain_report import _table, _n


def table(frame):
    return _table(["구분",*frame.columns],[(str(k),*map(_n,row)) for k,row in frame.iterrows()])


def heat(data,title,path):
    fig,ax=plt.subplots(figsize=(9,5),layout="constrained")
    image=ax.imshow(data.to_numpy(),aspect="auto",cmap="Blues",vmin=0,vmax=max(.1,data.max().max()))
    ax.set(xticks=range(len(data.columns)),xticklabels=data.columns,yticks=range(len(data)),yticklabels=data.index,title=title)
    for i,j in np.ndindex(data.shape):
        x=data.iloc[i,j]
        if pd.notna(x):
            ax.text(j,i,f"{x:.3f}",ha="center",va="center",color="white" if x>.6*image.norm.vmax else "black")
    fig.colorbar(image,ax=ax)
    fig.savefig(path,dpi=140)
    plt.close(fig)


def report(stage,tables):
    """Report equal-weight condition summaries, retaining undefined metrics."""
    batch=tables["batch_metrics"]
    process=batch.query("target == 'process_anomaly' and model != 'F06'").copy()
    process["condition"]=process.scenario.where(process.scenario!="S06","S06 "+(process.requested*100).astype(int).astype(str)+"%")
    primary=process.query("budget==0.05")
    p1=primary.query("policy=='P1'")
    active=p1[p1.positives>0]
    averages=active.groupby("model")[["ap","roc_auc","precision","recall","f1","f2","fpr"]].mean()
    mean_recall=active.groupby(["condition","model"]).recall.mean().unstack()
    heat(mean_recall,"Process recall | P1 5%",stage/"scenario_comparison.png")
    mech=tables["mechanism_metrics"].query("budget==0.05 and policy=='P1' and model!='F06' and positive>0")
    mechanism=mech.groupby(["group","model"]).recall.mean().unstack()
    heat(mechanism,"Mechanism recall | P1 5%",stage/"mechanism_heatmap.png")
    normal=primary[primary.scenario.eq("S08")].groupby(["model","policy"]).fpr.mean().unstack()
    ax=normal.plot.bar(rot=0,figsize=(8,4),ylabel="False positive rate",title="S08 | nominal 5%")
    ax.figure.tight_layout()
    ax.figure.savefig(stage/"false_alarm_comparison.png",dpi=140)
    plt.close(ax.figure)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for policy,ax in zip(["P1","P2"],axes):
        values=process.query("policy==@policy and positives>0").groupby(["model","budget"])[["candidate_rate","recall"]].mean()
        for model,part in values.groupby(level=0):
            ax.plot(part.candidate_rate,part.recall,"o-",label=model)
        ax.set(title=policy,xlabel="Actual review fraction",ylabel="Process recall")
        ax.legend()
    fig.savefig(stage/"budget_comparison.png",dpi=140)
    plt.close(fig)
    end=tables["end_to_end_metrics"].query("target=='process_anomaly' and policy=='P1' and budget==0.05 and model!='F06'")
    averages["end_recall"]=end.groupby("model").recall.mean()
    averages["normal_p2_fpr"]=normal.P2
    averages["seconds"]=tables["inference_cost"].groupby("model").seconds.mean()
    averages["worst_recall"]=mean_recall.min()
    averages["weakest_mechanism"]=mechanism.min()
    scores=averages.copy()
    scores["weakest_condition"]=mean_recall.idxmin()
    scores["weakest_signal"]=mechanism.idxmin()
    chosen=averages.sort_values(["ap","end_recall"],ascending=False).index[0]
    qa=tables["qa_metrics"].query("target=='process_anomaly' and scenario=='S05'")
    q=int(qa.Q.sum())
    missed=int(qa.positive_Q.sum())
    aux=batch.query("policy=='P1' and budget==0.05 and model!='F06' and positives>0")
    sensitivity=primary.query("scenario=='S06' and requested==0.1").groupby(["model","policy"])[
        ["prevalence","recall","candidate_rate"]].mean()
    policy=primary.groupby(["condition","policy"])[["prevalence","precision","recall","candidate_rate","false_per_1000"]].mean()
    failures=primary.query("policy=='P2'").groupby(["condition","model"]).candidate_rate.mean().unstack()
    lines=["# EXP-017 독립 합성 공정 평가","",
        "55개 배치에서 예측을 먼저 봉인했다. 5개 seed를 조건별로 같은 비중으로 평균했다. 주 지표 표는 공정 양성이 있는 배치의 P1 5% 평균이며 S06의 네 비율을 별도 조건으로 센다. 시나리오 간 유병률이 달라 AP와 함께 Recall·오경보·검토량을 본다. F06은 F04와 같은 결과여서 표에서 생략했다.","",
        *table(averages),"",
        f"합성 AP를 우선하고 동률이면 전체 Recall을 비교한 탐색적 통합 후보는 {chosen}이다. 이 우선순위는 사전 등록된 확증 판정 기준이 아니다. 기존 운영 모델을 유지한다. 선택 후 독립 성능을 확증하거나 모델·정책·생성기를 바꾸려면 새 평가 세트가 필요하다.","",
        "## 공정 이상과 별도 정답","",
        *table(aux.groupby(["target","model"])[["prevalence","ap","precision","recall"]].mean()),"",
        "각 정답은 중복을 유지한다. 공정 메커니즘은 한 행에 한 범주로 집계하며 compound는 열·부하에 재집계하지 않는다. 강도와 등급은 같은 관측의 별도 단면이다. S07의 독립 무작위 고장은 관측 신호가 없으므로 양성 비율과 가까운 AP나 우연한 검출을 물리적 탐지 근거로 해석하지 않는다.","",
        "## 조건과 정책","",*table(policy),"","P1은 통과 행 수에 예산을 곱해 올림한다. 고정 P2는 동점을 모두 포함하며 실제 검토량이 다르다. 아래는 P2의 실제 경보율이다.","",
        *table(failures),"","S08에서는 전부 음성이므로 경보율이 FPR이다. 양성이 없는 배치의 AP·Recall 및 단일 클래스 AUC는 미정의다.","",*table(normal),"",
        "S06 10%에서 P1의 최대 Recall은 min(1, 후보 수/양성 수)로 약 절반이다. P2의 추가 검토량을 고려해야 한다.","",*table(sensitivity),"",
        "## 기전·강도·품종별 공정 Recall","",*table(mechanism),""]
    for k in ("severity","type"):
        frame=tables[k+"_metrics"].query("policy=='P1' and budget==0.05 and model!='F06' and positive>0")
        lines.extend([*table(frame.groupby(["group","model"]).recall.mean().unstack()),""])
    lines+=["## QA와 전체 입력","",
        f"S05의 50,000행 중 {q}행을 거부했다. 이 중 공정 양성 {missed}행은 전체 평가에서 미탐으로 처리했다. 모델 경보와 거부 검토량은 서로 겹치지 않는다. 계산 불가 분모는 빈칸이다.","",
        *table(end[end.scenario.eq("S05")].groupby("model")[["recall","false_per_1000","review_per_1000","combined_per_1000"]].mean()),"",
        "## 모델별 해석과 한계",""]
    explanations={"F01":"8개 변수의 OCSVM 경계","F02":"토크·마모 부하의 최대 이탈","F03":"D4와 보정된 영역 상위 두 점수",
                  "F04":"D4와 동력 양측 꼬리의 최대값","F05":"D4와 온도차 하측 꼬리의 가중 평균"}
    for m,label in explanations.items():
        lines.append(f"- **{m}** · {label}. 최고 Recall 조건은 {mean_recall[m].idxmax()}({mean_recall[m].max():.4f}), 최저는 {mean_recall[m].idxmin()}({mean_recall[m].min():.4f})였다. 가장 낮은 기전은 {mechanism[m].idxmin()}({mechanism[m].min():.4f})였다.")
    lines+=["","F02·F03 대비 같은 배치의 차이는 paired_deltas.csv에 기록했다. 유의성 검정은 수행하지 않았다. 산출물의 seconds는 공통 D4 비용을 포함한 배치당 모델 계산 시간이다. 파일 크기와 로드는 공유 번들 기준이며 F06의 추가 추론 비용은 0이다. 동일 입력에서 반복 점수와 후보가 일치했다. 양쪽 후보가 모두 비면 Jaccard는 미정의다.",
        "","생성 조건은 실제 설비의 운전 분포와 다를 수 있다. 합성 환경의 일반화 결과이며 제조 현장의 원인 판정과 배포 효과는 미검증이다.",""]
    rates=failures[chosen]
    lines.extend([f"5% 고정 임계값에서 {chosen}의 실제 경보율은 S01 {rates['S01']:.2%}, S02 {rates['S02']:.2%}, S03 {rates['S03']:.2%}였다. "
                  f"평균·분산 변화 조건의 검토량은 S01의 {rates['S02']/rates['S01']:.2f}배였다. "
                  f"열관리 이상 Recall은 F04 {mechanism.loc['thermal','F04']:.4f}, F05 {mechanism.loc['thermal','F05']:.4f}였다. "
                  "열관리 누락 비용이 높은 현장에서는 통합 전에 별도로 검증해야 한다.",""])
    (stage/"report.md").write_text("\n".join(lines),encoding="utf8")
    return scores.reset_index()