"""EXP-016. Validate only on development streams and seal new data without scoring."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from synthetic_process import CONFIG, RAW, DERIVED, MECHANISMS, generate

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT/"artifacts/experiments/exp016"
VAULT = ROOT/"protected_exp017"
LABELS = ["process_anomaly","machine_failure","sensor_anomaly","random_failure"]


def save(path, obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprints(frame):
    return pd.util.hash_pandas_object(frame[RAW].astype(float).round(6),index=False)


def validate(x, truth, existing):
    """Reject duplicate records, invalid relations, schema leakage and inconsistent injections."""
    if list(x)!=["UID","Type",*RAW,*DERIVED] or not x.UID.equals(truth.UID) or not x.UID.is_unique:
        raise ValueError("Invalid feature schema or UID")
    scenario = truth.scenario_id.iloc[0]
    if not x.Type.isin(["L","M","H"]).all() or not x[RAW].isna().any(axis=1).equals(truth.missing):
        raise ValueError("Invalid grade or missingness")
    for col,(lo,hi) in zip(RAW,[(250,350),(250,370),(100,6000),(0,200),(0,400)],strict=True):
        if not x[col].dropna().between(lo,hi).all():
            raise ValueError(col)
    air,temp,speed,torque,wear = (x[c] for c in RAW)
    expected = np.column_stack([temp-air,torque*speed*2*np.pi/60,torque*wear])
    np.testing.assert_allclose(x[DERIVED],expected,equal_nan=True)
    if (fingerprints(x).isin(existing).any() or not truth.process_anomaly.equals(truth.anomaly_mechanism.isin(MECHANISMS))
            or (truth.random_failure & ~truth.machine_failure).any()
            or (truth.machine_failure & ~(truth.process_anomaly|truth.random_failure)).any()
            or (truth.missing & ~truth.sensor_anomaly).any()
            or (truth.sensor_anomaly.any() and scenario!="S05")
            or (truth.random_failure.any() and scenario!="S07")
            or (scenario=="S08" and truth[LABELS].any().any())
            or not truth.severity.gt(0).equals(truth[LABELS].any(axis=1))):
        raise ValueError("Cloned observation or invalid truth")


def _plots(example,stage):
    fig,axes = plt.subplots(2,3,figsize=(12,7))
    for col,ax in zip(RAW,axes.flat):
        for label,frame in example.items():
            ax.hist(frame[col],bins=36,density=True,histtype="step",label=label)
        ax.set_title(col)
    axes.flat[-1].axis("off")
    axes.flat[0].legend()
    fig.tight_layout()
    fig.savefig(stage/"feature_distributions.png")
    plt.close(fig)
    fig,axes = plt.subplots(1,3,figsize=(12,4),layout="constrained")
    for ax,(label,frame) in zip(axes,example.items(),strict=True):
        im = ax.imshow(frame[RAW].corr(),vmin=-1,vmax=1,cmap="coolwarm")
        names = ["Air","Process","RPM","Torque","Wear"]
        ax.set(title=label,xticks=range(5),yticks=range(5),yticklabels=names)
        ax.set_xticklabels(names,rotation=45)
    fig.colorbar(im,ax=axes)
    fig.savefig(stage/"correlation_comparison.png")
    plt.close(fig)


def build(stage,vault,development):
    """Freeze settings, validate fresh development streams and write held streams separately."""
    config = dict(CONFIG,source_sha256=sha(ROOT/"synthetic_process.py"))
    save(stage/"generator_config.yaml",config)  # JSON is a YAML 1.2 subset.
    existing = set(fingerprints(development))
    ids = set(development.UID)
    validation, diagnostics, manifest, scenarios = [],[],[],[]
    examples = {"Development":development}
    for scenario,(env,description,rates) in CONFIG["scenarios"].items():
        for rate in rates:
            args = (scenario,CONFIG["development_seed"],rate)
            x,y = generate(*args)
            validate(x,y,existing)
            for original, repeat in zip((x,y),generate(*args),strict=True):
                pd.testing.assert_frame_equal(original,repeat,check_exact=True)
            if ids.intersection(x.UID):
                raise ValueError("Development UID collision")
            ids.update(x.UID)
            if scenario in ("S01","S03"):
                examples[scenario] = x
            key = dict(scenario=scenario,environment=env,requested=rate)
            validation.append(dict(**key,seed=args[1],rows=len(x),missing=int(y.missing.sum()),
                rare_normal=int(y.rare_normal.sum()),without_failure=int((y.process_anomaly & ~y.machine_failure).sum()),
                **y[LABELS].mean().to_dict(),clones=0,reproducible=True))
            for col in RAW+DERIVED:
                values = x[col]
                diagnostics.append(dict(**key,feature=col,minimum=values.min(),maximum=values.max(),
                    mean=values.mean(),std=values.std(),**x[RAW].corrwith(values).to_dict()))
            scenarios.append(dict(**key,description=description,rows_per_seed=CONFIG["rows"]))
    _plots(examples,stage)
    pd.DataFrame(validation).to_csv(stage/"generation_validation.csv",index=False)
    pd.DataFrame(diagnostics).to_csv(stage/"distribution_diagnostics.csv",index=False)
    save(stage/"scenario_manifest.json",scenarios)
    for folder in ("inputs","truth"):
        (vault/folder).mkdir()
    for spec in scenarios:
        for seed in CONFIG["evaluation_seeds"]:
            x,y = generate(spec["scenario"],seed,spec["requested"])
            if ids.intersection(x.UID) or fingerprints(x).isin(existing).any():
                raise ValueError("UID collision or duplicated development row")
            ids.update(x.UID)
            run_id = y.run_id.iloc[0]
            entry = dict(run_id=run_id,seed=seed,**spec,actual_rates=y[LABELS].mean().to_dict())
            for folder,frame in (("inputs",x),("truth",y)):
                path = vault/folder/(run_id+".csv")
                frame.to_csv(path,index=False)
                entry[folder] = dict(path=path.relative_to(vault).as_posix(),sha256=sha(path))
            manifest.append(entry)
    save(stage/"dataset_manifest.json",dict(config_sha256=sha(stage/"generator_config.yaml"),
        rows=sum(r["rows_per_seed"] for r in manifest),runs=manifest))
    (stage/"report.md").write_text("""# EXP-016 합성 공정 생성기

[UCI AI4I 2020](https://archive.ics.uci.edu/dataset/601/ai4i) 설명을 참고했다. 등급 비율, 등급별 마모 증가와 약 10 K의 온도차를 참고한 모의 환경이다. 미공개 생성 과정의 복원 여부는 미검증이다. 개발 관측은 중복 검사 및 그림의 분포·상관 비교에만 사용했다. 생성 모수는 설계 가정이다.

G1은 평균 회귀하는 주변 온도, 열부하, 토크에 조건부인 회전속도, 등급별 누적 마모와 공구 교체를 모사한다. G2는 속도 탄력성과 주기적 온도 변화를 바꾸고 S03에서 회전 관계, S04에서 열·동력·과부하 주입 방향을 변경한다. 40행마다 운전 상태가 달라진다. 열·동력·부하·열화·의존관계·복합 주입 강도는 1~3이다. 공정 이상 시 강도에 비례한 확률로 고장을 생성한다. S05 측정 이상과 결측은 별도 플래그로 남긴다. S07은 독립 고장만, S08은 희소 정상 운전을 포함한 무고장 조건이다.

개발 seed 16000에서 11개 조건의 물리 범위, 파생식, 라벨 관계, UID, 기존 공정 5열과 소수 6자리 기준 복제 여부 및 반복 일치를 점검했다. 분포와 상관 진단은 개발용이다. 평가용 16101~16105 각각 조건당 10,000행이다. S06은 네 비율을 별도로 생성해 총 55개 배치 550,000행이다. 실제 주입률과 해시는 dataset_manifest.json에 있다.

protected_exp017/inputs와 truth는 UID로 연결하고 별도 보관한다. 두 폴더의 CSV는 Git에서 제외한다. 실측 현장 대표성과 탐지 성능은 미검증이다. 생성 모듈은 모델과 독립적이다. python experiment_synthetic.py로 새 작업 트리에서 재현한다.
""",encoding="utf8")


def run():
    """Use development data for clone checks only. Never load a frozen detector."""
    if any(p.exists() or p.is_symlink() or p.resolve()!=p for p in [OUTPUT,VAULT]):
        raise FileExistsError("Existing or redirected synthetic output")
    from experiment_freeze import inputs, development, prior
    import sys
    common,paths = inputs()
    audit = prior.baseline._AccessAudit(ROOT,paths)
    sys.addaudithook(audit)
    try:
        before = prior.scaling._sha_snapshot(paths)
        frame = development(common,before)
        with TemporaryDirectory(dir=ROOT) as tmp:
            stage,vault = Path(tmp)/"metadata",Path(tmp)/"private"
            stage.mkdir()
            vault.mkdir()
            build(stage,vault,frame)
            if audit.denied or before!=prior.scaling._sha_snapshot(paths):
                raise RuntimeError("Integrity failure")
            vault.rename(VAULT)
            try:
                stage.rename(OUTPUT)
            except Exception:
                VAULT.rename(vault)
                raise
    finally:
        audit.active = False


if __name__=="__main__":
    run()