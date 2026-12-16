"""Publish EXP-017A descriptive evidence."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from generalization_diagnostics import DOM, NUMERIC, dump, ROOT


def heat(stage,name,d):
    fig,ax=plt.subplots(figsize=(10,5))
    im=ax.imshow(d.to_numpy(float),aspect="auto",cmap="viridis")
    ax.set_xticks(range(len(d.columns)),d.columns,rotation=25,ha="right")
    ax.set_yticks(range(len(d)),d.index)
    ax.set_title(name.replace("_"," "))
    for i,row in enumerate(d.values):
        for j,v in enumerate(row):
            ax.text(j,i,f"{v:.3f}",ha="center",va="center",color="white",bbox=dict(facecolor="black",alpha=.45,pad=1))
    fig.colorbar(im,ax=ax)
    fig.tight_layout()
    fig.savefig(stage/(name+".png"),dpi=140)
    plt.close(fig)


def publish(stage,t,before,n):
    """Render diagnostics from verified tables without optimizing any model."""
    delta=t["paired_deltas"].query("target=='process_anomaly'")
    d=delta.groupby(["test","model"]).delta_ap.mean().unstack()
    c=t["cross_environment_metrics"]
    matched=c.query("target=='process_anomaly' and experiment in ['E4','E5']")
    matrix=matched.groupby(["experiment","test","model"]).ap.mean().unstack()
    matrix.index=[" ".join(k) for k in matrix.index]
    shifts=t["distribution_shift_metrics"].pivot(index="group",columns="feature",values="normalized")
    diag=t["calibration_diagnostics"]
    zero=diag[diag.score.isin(DOM)].pivot(index="group",columns="score",values="zero")
    pos=t["missed_anomaly_analysis"].copy()
    pos["hits"]=pos.n.where(pos.outcome=="TP",0)
    def recall(key):
        a=pos.groupby([key,"model"])[["hits","n"]].sum()
        return (a.hits/a.n).unstack()
    mech=recall("anomaly_mechanism")
    sev=recall("severity")
    for file,frame in [("feature_distribution_comparison",shifts),("score_distribution_comparison",zero),
                       ("cross_environment_heatmap",matrix),("error_analysis",mech)]:
        heat(stage,file,frame)
    labels=t["label_comparison"]
    ap=labels.groupby(["label","model"]).ap.mean().unstack()
    rates=diag[diag.score.str.startswith("F")].pivot(index="group",columns="score",values="p2_rate")
    neg=t["false_alarm_analysis"]
    rare=neg[(neg.scenario_id=="S08")&(neg.model=="F01")]
    fpr=rare.assign(alert=rare.n*rare.p2).groupby("rare_normal")[["alert","n"]].sum()
    hist=t["selection_bias_diagnostics"].groupby("stage")[["variants","inner_grid_size","screen_best","nested_best","gap"]].first()
    evidence=[
        ("학습 환경","지지",f"S03 F01 AP Δ {d.loc['S03','F01']:+.4f}"),
        ("환경 일치만으로 회복","반대",f"S01 F04 Δ {d.loc['S01','F04']:+.4f}, S04 F01 Δ {d.loc['S04','F01']:+.4f}"),
        ("환경 내 난이도","지지",f"S04 동일 환경 AP 범위 {matrix.loc['E4 S04'].min():.4f}~{matrix.loc['E4 S04'].max():.4f}"),
        ("정답 정의 영향","지지",f"F04 L3/L4 AP {ap.loc['L3','F04']:.4f}/{ap.loc['L4','F04']:.4f}, 양성률도 다름"),
        ("EXP-012 전면 재발","불충분",f"Q3 최대 0 비율 {zero.max().max():.5f}"),
        ("프로젝트 선택 편향 크기","확인 불가","독립 AI4I 표본 부재")]
    pd.DataFrame(evidence,columns=["hypothesis","assessment","evidence"]).to_csv(stage/"hypothesis_assessment.csv",index=False)
    dump(stage/"summary.json",dict(scored=n,paired=len(t["paired_deltas"]),delta_ap=d.to_dict(),
        prior_sha256={p.relative_to(ROOT).as_posix():v for p,v in before.items()},protected_attempts=0,
        replayed_batches=45,models=15,decision="EXP-018 deferred"))
    def table(frame):
        return "\n~~~\n"+"\n".join(line.rstrip() for line in frame.round(4).to_string().splitlines())+"\n~~~\n"
    report=f"""# EXP-017A 일반화 진단

## 핵심 근거

같은 UID와 정답에서 합성 학습 E4와 AI4I 동결 E5의 공정 AP를 비교했다. 5개 seed 평균이다.
{table(matrix)}
E4 − E5
{table(d)}
S03의 F01은 환경 일치로 개선됐지만 S04에서는 하락했다. F02·F03은 환경을 맞춰도 S04에서 특히 낮았다. 단순 D4와 보완 영역의 효과가 환경에 따라 달랐다. 학습과 보정 자료를 함께 바꾼 효과이며 두 효과를 분리할 수 없다.

G1 S01과 G2 S03·S04에서 EXP-016 설정을 유지하고 seed 허용 목록만 교체했다. 각 환경에서 17101~5, 17201~5, 17301~5의 독립 운전 배치 각 1만 행 중 순서대로 앞 6400행 적합, 별도 1600행 P2 보정, 평가 1만 행을 사용했다. 주입 관측을 유지하고 수치 입력만 전달했다. F03은 EXP-015 설정과 Q3 dual 합 정규화를 유지했다. 보정 뒤 재적합하지 않았다. 진단 모델은 로컬 protected_exp017a에만 저장했다. 45개 배치 재생 해시와 환경별 첫 모델 재로드 점수를 확인했다.

## 분포와 정답

AI4I 개발 고장 0은 정상 대리군이다. 합성 공정 음성은 QA 통과 후 센서·무작위 고장을 포함하고 clean은 둘 다 제외했다. 개발 대리군 십분위 중복 경계를 합치고 양 끝을 무한대로 열어 각 구간에 0.5건을 더했다. 그림의 거리는 Wasserstein / 원 Train IQR이다. S01 최대 이동 변수는 {shifts.loc['S01'].idxmax()} ({shifts.loc['S01'].max():.3f})다. 조건부 구간과 상관 변화도 함께 저장했다.

양성 단면은 각 정답의 전체 음성 백분위 구간에서 겹치는 확률질량과 음성 IQR 단위 중앙값 차이를 사용했다. 단독 AP/AUC는 특징의 Train 중앙값 절대 이탈 또는 원 점수 기준이다. 개발 동결 점수는 적합 행을 포함한 기술 통계다. E1은 기존 교차검증을 사용했다. AI4I 개별 고장 유형은 추정하지 않았다.

동일 배치 점수의 AP 평균이다. L1 공정 이상, L2 기계 고장, L3 둘 모두, L4 고장 없는 공정 이상이다. 양성이 없는 배치는 제외해 라벨별 유효 배치가 다르다. 양성률과 AP/양성률은 label_comparison에서 함께 확인한다. L2도 AI4I와 발생 규칙이 달라 직접 환산할 수 없다.
{table(ap)}
## 점수와 오류

P1 5%는 순위 기준이다. F03 내부 D1~5의 Q3 ECDF 0 비율은 다음과 같다. 양 끝 집중과 정규화 기준 이탈은 calibration_diagnostics에 기록했다. F01은 원 결정 점수, F02·F04·F05는 경험 꼬리라 ECDF 경계로 해석하지 않는다.
{table(zero)}
P2 고정 기준 경보율은 분포 이동에 민감하다. S08 F01의 희소 정상 여부별 경보율은 {(fpr.alert/fpr.n).round(4).to_dict()}다. P2 변동으로 P1 AP 하락을 설명할 수 없다.
{table(rates)}
P1 메커니즘과 강도별 합산 Recall이다. F04 열관리와 F05 동력·의존 이탈 미탐은 보완 영역의 한계를 보여준다. 오류 표의 수치는 집단 평균이며 iqr 열은 Train 중앙값 대비 부호 있는 이탈, shared는 다른 모델도 후보로 지목한 비율이다.
{table(mech)}
{table(sev)}
## 선택 편향과 한계

기록된 비교 이름 수와 내부 도메인 또는 특징별 격자 수, 탐색 최고와 중첩 절차 AP 차이다. AE 반복은 fold 내 평균했다. 서로 다른 비교군의 차이는 편향 추정량으로 사용할 수 없다.
{table(hist)}
동일 외부 fold를 보고 다음 특징과 실험을 설계했으므로 각 단계 내부 선택을 중첩해도 연구 전체의 선택 편향은 남는다. 개발과 합성 AP 차이를 과적합 크기로 볼 근거가 없다. EXP-017은 사후 진단용이며 독립 AI4I·현장 성능과 원인별 기여율은 미확인이다. 연속 관측 독립성이나 유의성을 가정하지 않았다. 운영 모델을 유지하고 EXP-018 통합을 보류한다.
"""
    (stage/"report.md").write_text(report,encoding="utf8")
