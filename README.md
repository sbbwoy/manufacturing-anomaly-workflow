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

## One-Class SVM 최종 Test 평가

저장 모델과 고정 임계값으로 AI4I Test 2,000건을 한 번 평가했다. Test AP는 0.206055, ROC-AUC는 0.823689였으며 후보는 112건(5.60%)이었다. [Validation/Test 비교와 한계](artifacts/ocsvm_final_holdout/report.md) · [UID별 오탐·미탐](artifacts/ocsvm_final_holdout/test_errors.csv) · [PR 곡선](artifacts/ocsvm_final_holdout/pr_curve.png) · [혼동행렬](artifacts/ocsvm_final_holdout/confusion_matrix.png)

AI4I Test는 과거 전체 데이터 EDA와 Logistic Regression 평가에 사용됐다. Machine failure 라벨은 이상탐지의 대리 지표다.
