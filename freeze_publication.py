"""EXP-015 artifact metadata and fail-closed verification."""
import json
import platform
import subprocess
from importlib.metadata import version

import pandas as pd
from experiment_freeze import ROOT, DEST, dump, digest, cutoff, SEED, cal, prior


def verify(directory=DEST):
    """Reject changed policy, implementation or binary before any deserialization."""
    if digest(directory/"frozen_model_manifest.json") != (directory/"manifest.sha256").read_text().strip():
        raise ValueError("Frozen manifest mismatch")
    manifest = json.loads((directory/"frozen_model_manifest.json").read_text(encoding="utf8"))
    for base, group in ((directory,"files"),(ROOT,"sources")):
        for name,expected in manifest[group].items():
            path = base/name
            if path.resolve()!=path or digest(path)!=expected:
                raise ValueError(f"Frozen file mismatch: {name}")
    return manifest


def publish(stage,info,scores,before,hashes):
    data = pd.read_csv(ROOT/prior.DESTINATION/"aggregate_metrics.csv")
    rows = data[data.budget.eq(.05)].set_index("model").loc[
        ["B0","B5","B4","M1:max","M2:mean","NESTED"]].reset_index()
    rows.insert(0,"id",list(scores))
    rows.drop(columns=["seconds_mean","seconds_std"]).to_csv(stage/"model_comparison.csv",index=False)
    policies = {"P1":{"primary":.05,"auxiliary":[.01,.03,.1],"rule":"ceil(rate * accepted batch size), descending score then ascending UID; no alerts on empty batch"},
                "P2":{"rule":"score >= threshold, include ties; fitted once on disjoint development calibration rows",
                      "primary":.05,"thresholds":{k:{str(b):cutoff(v,b) for b in cal.BUDGETS} for k,v in scores.items()}}}
    dump(stage/"threshold_policy.json",policies)
    (stage/"evaluation_protocol.md").write_text("""# EXP-017 사전 등록

EXP-016 설정과 데이터 해시를 확인하고 동결된 F01~F06을 같은 입력에 한 번 적용한다. 별칭은 점수를 공유한다. UID로 분리된 정답은 예측을 고정한 후에만 연결한다. 시나리오·비율·seed 조합을 한 배치로 한다. 결측·비유한·비물리 값과 미지 등급은 QA 거부로 기록한다. 입력 수 N, 거부 수 Q, 점수 가능 수 N−Q와 각 집단의 양성을 보고한다.

P1과 P2 각각 5%를 주 비교, 1/3/10%를 보조 비교로 사용한다. 공정 이상을 주 정답으로 하고 기계 고장·센서 이상·무작위 고장 각각에 대해 AP, ROC-AUC, Precision, Recall, F1, F2, FPR, 혼동행렬을 점수 가능 집합에서 산출한다. AP·AUC는 연속 점수로 계산한다. 시나리오·메커니즘·강도·Type별 Recall을 기록한다. 양성이 없으면 AP와 Recall은 미정의, 한 클래스이면 AUC 미정의, 다른 분모 0도 미정의로 둔다. 정상 환경은 경보율과 FPR을 보고한다.

전체 N 기준 거부는 미탐지로 처리해 전체 양성 대비 TP, 전체 음성 대비 FP, 전체 경보율, Precision, F1/F2와 1천 건당 검토량·오경보를 보고한다. 거부 검토량은 별도 집계한다. 시나리오와 주입률별 5개 seed의 평균·표본 표준편차·최솟값·최댓값·유효 수를 기록한다. 동일 입력 반복 추론 후보 Jaccard, seed 간 경보율 변동, 모델 크기와 로드·추론 시간을 비교한다. 기존 B4와 단순 D4 대비 동일 예산 AP·Recall과 Precision, 등급별 저하·안정성·비용을 함께 판단한다. 절대 목표는 없다.

평가 결과를 본 뒤 모델·정책·생성기를 바꾸면 새로운 독립 평가 세트를 준비한다. 이번 단계에서는 합성 평가를 실행하지 않는다.
""",encoding="utf8")
    report = f"""# EXP-015 개발 최적화 종료

Train·Validation 전체 내부 3-fold에서 기존 EXP-012 선택과 EXP-014 선택을 실행했다. 고장 대리 라벨은 설정 선택에 사용했다. F03은 {info['method']}, F06은 {info['choice']}로 확정했다. F06은 {info['alias']}의 결과를 공유한다. 개발 성능은 기존 15개 fold 평균과 표준편차다. 반복 선택 편향이 남아 있고 최종 번들의 독립 성능은 미검증이다.

P2의 20%는 최종 적합에서 제외했다. 전체 내부 선택에는 참여했으므로 독립 평가 표본으로 사용할 수 없다. F03의 D4는 기존 교차 적합 ECDF를 사용하고 영역별 OCSVM은 적합용 80%에서 내부 3-fold 미학습 점수를 dual 계수 합으로 나눈 Q3 기준 분포를 사용한다. 최종 모델의 음의 결정값도 같은 방식으로 정규화한다. 임계값 산정 후 재적합하지 않았다. 정책의 고정값은 threshold_policy.json에 있다. 동결 검증 후에만 로드한다. 운영 번들은 유지한다.
"""
    (stage/"report.md").write_text(report,encoding="utf8")
    hashes.update({p.name:digest(p) for p in stage.iterdir() if p.is_file()})
    sources = {p.name:digest(p) for p in ROOT.glob("*.py") if p.name.startswith(("experiment_","preprocess","freeze_")) and p.name!="experiment_synthetic.py"}
    dump(stage/"frozen_model_manifest.json",dict(version="EXP-015.1",seed=SEED,**info,files=hashes,sources=sources,
        base_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        training_sha256={str(p.relative_to(ROOT)):h for p,h in before.items()},
        features=cal.FEATURES,process="ProcessFeatures: process-air K, torque * rpm * 2π/60 W, torque * wear Nm min",
        definitions={"F01":"StandardScaler A5 RBF nu=.03 gamma=.01 negative decision",
                     "F02":"max D4 -log((n+1-count(abs deviation from median < observed))/(n+1))",
                     "F03":"0.7 ECDF(F02) + 0.3 mean(top two calibrated D1-D5 StandardScaler RBF negative margins)",
                     "F04":"max(F02, directional_tail(power,two_sided))",
                     "F05":"0.7 F02 + 0.3 directional_tail(temperature difference,lower)",
                     "F06":"EXP014 select, shared alias"},environment={"python":platform.python_version(),
                     **{n:version(n) for n in ("numpy","scipy","pandas","scikit-learn","joblib")}},
        command="python experiment_freeze.py (fresh checkout without exp015)",protected_attempts=0))
    (stage/"manifest.sha256").write_text(digest(stage/"frozen_model_manifest.json")+"\n",encoding="ascii")


def load_verified(directory=DEST):
    """Verify the complete seal before loading a trusted local development bundle."""
    import joblib
    verify(directory)
    return joblib.load(directory/"frozen_models"/"development.joblib")