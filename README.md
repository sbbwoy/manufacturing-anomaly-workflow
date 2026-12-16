# manufacturing-anomaly-workflow
An automated workflow for detecting anomalies and analyzing manufacturing process data.

## 신규 공정 CSV 추론

```sh
python run_workflow.py --input examples/incoming.csv --output results/week5-demo
```

한 줄에 관측 한 건인 UTF-8 CSV를 사용한다. 필수 열은 양의 정수형 고유 `UID`, 문자열 `Product ID`, `Type`(L/M/H), 유한한 수치형 `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`이다. 라벨·고장 플래그는 선택 사항이며 추론 특징에서 제외한다. 선택 열 `source_row`는 0부터 시작하는 원본 위치, `csv_row`는 헤더를 포함한 줄 번호다. 둘 다 생략하면 입력 순서로 부여한다.

기본 설정은 [config/workflow.json](config/workflow.json)이다. 다른 신뢰할 수 있는 번들은 `--config <config.json>`으로 지정한다. 설정 안의 상대 경로는 설정 파일 위치 기준이다. 모델·전처리기·Validation 임계값 출처의 SHA-256을 설정값과 대조하고 특징 순서를 검사한다. 사용자 지정 설정에도 임계값 출처 파일의 바이트 기준 SHA-256을 `threshold_source_sha256`에 지정한다.

새 출력 폴더에는 다음 파일이 생긴다.

| 파일 | 내용 |
|---|---|
| predictions.csv / candidates.csv | 전체 입력 순서의 식별자·위치·점수·판정 / 점수순 후보의 원 단위 공정값 |
| summary.json | 입력·후보 수, 품질 지표와 분모, 설정, 임계값, SHA-256 대조 결과, 실행 시간 |
| scores.png / process.png | 고정 임계값과 점수 분포 / 집단별 공정값 분포 |
| report.md / run.log | 품질 지표·무결성·실행 시간·집단별 중앙값 / 단계별 상태와 실행 시간 |

- 결측률은 CSV 파싱 시 결측으로 인식한 값과 공백만 있는 값의 수를, 존재하고 이름이 고유한 필수 열의 전체 셀 수로 나눈 값이다. 누락·중복 열은 별도 진단 항목에 기록하고, 분모가 없으면 미평가로 표시한다.
- 범위 이탈률의 분모는 범위가 정의된 공정 열의 유한 수치 셀 수다. 이 분모 중 정의된 범위 밖의 셀이 분자다. 기본 번들에 QA 범위 정의가 없어 미평가로 표시한다.
- 후보 비율은 고정 Validation 임계값 이상인 관측 수를 점수를 산출한 전체 관측 수로 나눈 값이다. 실행 시간은 실행 시작부터 결과 요약 작성 직전까지의 초 단위 경과 시간이다.

기존 출력은 보존하고 새 실행은 완료된 결과를 한 번에 게시한다. 실패 시 종료 코드는 1이며 오류는 표준 오류에 출력한다. 출력 상위 폴더에 쓸 수 있으면 `<output>.failed.*.log`에 오류와 그 시점까지 확인한 입력 품질·무결성 정보를 기록한다.

## Development Log

- [2026-12-02 통합 이상탐지 워크플로우 MVP 개발 보고서](docs/build-log/2026-12-02-workflow-mvp-development-report.md)

- [2026-12-02 이상 후보 분석 개발 보고서](docs/build-log/2026-12-02-development-report.md)

- [2026-11-16 제조 공정 이상탐지 워크플로우 개발 리포트](docs/build-log/2026-11-16-development-report.md)
- [2026-11-25 비지도 이상탐지 모델 비교 보고서](docs/build-log/2026-11-25-development-report.md)

## Validation 이상 후보 검토

`python analyze_candidates.py`로 저장된 네 모델 점수와 Validation 추적정보를 분석한다. 기본 결과는 [분석 보고서](artifacts/anomaly_analysis/report.md), [후보 목록](artifacts/anomaly_analysis/candidates.csv), [변수 분포](artifacts/anomaly_analysis/process.png)에 있다. 기본 폴더가 이미 있으면 `python analyze_candidates.py --output artifacts/anomaly_analysis_repeat`처럼 새 경로를 지정한다.

## 개발 실험 결과

개발 실험은 AI4I의 Train·Validation에서 공정 이상 검토 후보를 비교한다. 고장 라벨은 사후 평가의 대리 지표로 사용한다. 아래 결과의 5% 후보 예산은 개발 비교 기준이며, 신규 공정 CSV 추론에는 저장된 전처리기·One-Class SVM·고정 Validation 임계값을 사용한다.

| 실험 | 검토 내용 | 보고서 |
| --- | --- | --- |
| EXP-001–002 | 기준선 재현, 분할 누수 감사, 라벨·Type별 오류 진단 | [보고서](artifacts/experiments/exp001_002/report.md) |
| EXP-003–004 | 특징 제거와 스케일링, Type 원핫 제외의 효과 | [보고서](artifacts/experiments/exp003_004/report.md) |
| EXP-005–006 | OCSVM 중첩 튜닝, 비지도 모델 및 Autoencoder 비교 | [보고서](artifacts/experiments/exp005_006/report.md) |
| EXP-007–008 | 후보 예산, 고정 임계값, 순위 앙상블과 재학습 안정성 | [보고서](artifacts/experiments/exp007_008/report.md) |
| EXP-010–011 | 허용 라벨 진단과 공정 영역별 점수의 중첩 통합 | [보고서](artifacts/experiments/exp010_011/report.md) |
| EXP-012 | ECDF 0점 집중 원인, 동일 모델 점수 보정, 영역별 OCSVM 튜닝 | [보고서](artifacts/experiments/exp012/report.md) |

EXP-012는 같은 미학습 관측을 비교해 학습 크기에 따른 점수 척도 차이와 ECDF의 하단 압축을 확인했다. 외부 영역 점수의 평균 0점 비율은 기존 OOF ECDF에서 58.57%, 동일 모델의 미학습 보정 점수로 기준분포를 만들었을 때 0.06%였다.

동일 5% 후보 예산에서 보정·튜닝 결합의 AP는 0.4970, Precision@K는 0.3692, Recall@K는 0.5451이었다. EXP-011 중첩 방식의 AP는 0.4608이었고, 재학습 후보 Jaccard는 0.9655에서 0.9362로 낮아졌다. 독립 현장 데이터 성능은 미검증이며 운영 모델과 경보 설정은 기존 구성을 유지한다. [비교 그래프](artifacts/experiments/exp012/calibration_comparison.png) · [실험 계획 및 검증 기록](PLANS.md)

## 비교 모델 동결 및 독립 합성 데이터

[EXP-013](artifacts/experiments/exp013/report.md)과 [EXP-014](artifacts/experiments/exp014/report.md)를 거쳐 개발 자료 기반 최적화를 종료했다. [EXP-015](artifacts/experiments/exp015/report.md)에서 후보 6개를 동결했다. F03은 Q3, F06은 F04와 같은 M1 최대값을 사용한다. P1은 배치 상대 순위, P2는 미학습 보정 1,600행에서 정한 [고정 임계값](artifacts/experiments/exp015/threshold_policy.json)을 쓴다. 실험용 번들은 freeze_publication.load_verified()로 검증 후 로드한다.

[EXP-016](artifacts/experiments/exp016/report.md)은 8개 시나리오와 5개 평가 seed로 55만 행을 생성했다. S06은 네 가지 주입률을 별도 배치로 구성한다. 평가 CSV는 로컬 protected_exp017/inputs 및 protected_exp017/truth에 따로 두며 Git에서 제외한다. 입력에는 UID가 연결 키로 포함되며 모델에는 공정 수치 8개만 전달한다. 합성 성능 평가는 [EXP-017 사전 등록 계획](artifacts/experiments/exp015/evaluation_protocol.md)에 따라 완료했다.

재현하려면 기존 EXP-014까지의 허용 입력이 있고 EXP-015·016 출력이 없는 새 작업 트리에서 Python 3.14.7로 다음 명령을 실행한다. 기존 출력이 있으면 실행이 중단된다.

```powershell
python experiment_freeze.py
python experiment_synthetic.py
```

## EXP-017 독립 합성 평가

[평가 보고서](artifacts/experiments/exp017/report.md)에서 공정 이상 양성이 있는 45개 배치의 P1 5% 평균 AP는 F04가 0.2147로 가장 높았다. 전체 입력 Recall은 0.2936이었다. F04의 열관리 이상 Recall은 0.0398이었고 고정 임계값 경보율은 분포 이동에 민감했다. F04를 후속 통합 검토 후보로 제안한다. 현장 배포 판단과 선택 후 독립 성능 확인에는 새 데이터가 필요하다.

동결된 입력·정답 폴더가 있는 환경에서 새 작업 트리의 python experiment_independent.py --vault PATH로 실행한다. PATH는 protected_exp017 디렉터리다. --phase infer로 예측만 봉인한 뒤 --phase evaluate로 해시를 재검증하고 정답을 연결할 수 있다. 대용량 예측은 Git에서 제외한 protected_exp017_predictions에 보관한다. 기존 결과 폴더는 덮어쓰지 않는다.

## One-Class SVM 최종 Test 평가

저장 모델과 고정 임계값으로 AI4I Test 2,000건을 한 번 평가했다. Test AP는 0.206055, ROC-AUC는 0.823689였으며 후보는 112건(5.60%)이었다. [Validation/Test 비교와 한계](artifacts/ocsvm_final_holdout/report.md) · [UID별 오탐·미탐](artifacts/ocsvm_final_holdout/test_errors.csv) · [PR 곡선](artifacts/ocsvm_final_holdout/pr_curve.png) · [혼동행렬](artifacts/ocsvm_final_holdout/confusion_matrix.png)

AI4I Test는 과거 전체 데이터 EDA와 Logistic Regression 평가에 사용됐다. Machine failure 라벨은 이상탐지의 대리 지표다.

## EXP-017A 일반화 진단

[진단 보고서](artifacts/experiments/exp017a/report.md) · [동일 평가 배치 비교](artifacts/experiments/exp017a/paired_deltas.csv)

신규 합성 45개 배치에서 학습·보정·평가 운전 스트림을 분리했다. 같은 평가 자료에서 합성 학습으로 바꾸면 F01 AP는 S03에서 0.0684 상승했지만 S04에서 0.0691 하락했다. EXP-017의 F04 AP는 공정 이상 기준 0.2147, 기계 고장 기준 0.1314였다. 개발 고장 라벨과 합성 공정 라벨의 AP 차이만으로 과적합 정도를 추정할 수 없다. 운영 모델은 유지하며 EXP-018 통합을 보류한다.

동결 파일과 봉인 예측이 있는 새 작업 환경에서 아래 명령을 사용한다. 기존 출력과 로컬 진단 모델을 덮어쓰지 않는다. 교차 실험만 완료된 경우 --phase report로 이어서 실행한다.

~~~powershell
python experiment_generalization.py --vault protected_exp017 --predictions protected_exp017_predictions
~~~
