# manufacturing-anomaly-workflow
An automated workflow for detecting anomalies and analyzing manufacturing process data.

## 신규 공정 CSV 추론

```sh
python run_workflow.py --input examples/incoming.csv --output results/run-001
```

한 줄에 관측 한 건인 UTF-8 CSV를 사용한다. 필수 열은 양의 정수형 고유 `UID`, 문자열 `Product ID`, `Type`(L/M/H), 유한한 수치형 `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`이다. 라벨·고장 플래그는 선택 사항이며 추론 특징에서 제외한다. 선택 열 `source_row`는 0부터 시작하는 원본 위치, `csv_row`는 헤더를 포함한 줄 번호다. 둘 다 생략하면 입력 순서로 부여한다.

기본 설정은 [config/workflow.json](config/workflow.json)이다. 다른 신뢰할 수 있는 번들은 `--config <config.json>`으로 지정한다. 설정 안의 상대 경로는 설정 파일 위치 기준이다. 저장된 모델·전처리기의 SHA-256과 특징 순서를 검사한 후 Validation 임계값을 불러온다.

새 출력 폴더에는 다음 파일이 생긴다.

| 파일 | 내용 |
|---|---|
| predictions.csv / candidates.csv | 전체 입력 순서의 식별자·위치·점수·판정 / 점수순 후보의 원 단위 공정값 |
| summary.json | 입력·후보 수와 비율, 설정, 임계값 및 SHA-256 |
| scores.png / process.png | 고정 임계값과 점수 분포 / 집단별 공정값 분포 |
| report.md / run.log | 집단별 중앙값과 한계 / 단계별 상태와 실행 시간 |

기존 출력은 보존한다. 실패 시 종료 코드는 1이며 오류는 표준 오류 및 쓰기 가능한 출력 상위 폴더의 `<output>.failed.*.log`에 기록한다.

## Development Log

- [2026-12-02 통합 이상탐지 워크플로우 MVP 개발 보고서](docs/build-log/2026-12-02-workflow-mvp-development-report.md)

- [2026-12-02 이상 후보 분석 개발 보고서](docs/build-log/2026-12-02-development-report.md)

- [2026-11-16 제조 공정 이상탐지 워크플로우 개발 리포트](docs/build-log/2026-11-16-development-report.md)
- [2026-11-25 비지도 이상탐지 모델 비교 보고서](docs/build-log/2026-11-25-development-report.md)

## Validation 이상 후보 검토

`python analyze_candidates.py`로 저장된 네 모델 점수와 Validation 추적정보를 분석한다. 기본 결과는 [분석 보고서](artifacts/anomaly_analysis/report.md), [후보 목록](artifacts/anomaly_analysis/candidates.csv), [변수 분포](artifacts/anomaly_analysis/process.png)에 있다. 기본 폴더가 이미 있으면 `python analyze_candidates.py --output artifacts/anomaly_analysis_repeat`처럼 새 경로를 지정한다.
