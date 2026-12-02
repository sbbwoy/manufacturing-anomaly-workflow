# manufacturing-anomaly-workflow
An automated workflow for detecting anomalies and analyzing manufacturing process data.

## Development Log

- [2026-11-16 제조 공정 이상탐지 워크플로우 개발 리포트](docs/build-log/2026-11-16-development-report.md)
- [2026-11-25 비지도 이상탐지 모델 비교 보고서](docs/build-log/2026-11-25-development-report.md)

## Validation 이상 후보 검토

`python analyze_candidates.py`로 저장된 네 모델 점수와 Validation 추적정보를 분석한다. 기본 결과는 [분석 보고서](artifacts/anomaly_analysis/report.md), [후보 목록](artifacts/anomaly_analysis/candidates.csv), [변수 분포](artifacts/anomaly_analysis/process.png)에 있다. 기본 폴더가 이미 있으면 `python analyze_candidates.py --output artifacts/anomaly_analysis_repeat`처럼 새 경로를 지정한다.
