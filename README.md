# PilotNet on NPU — Vision AI 자율주행 조향 제어

WE-Meet 기업 멘토링 프로젝트(멘토 기업 Telechips) "NPU 기반 Vision AI 자율주행제어"의 모델 실험 코드다. 카메라 한 장(또는 최근 몇 장)을 받아 조향값을 내는 PilotNet을, NPU에 올릴 수 있는 연산만 쓰는 범위 안에서 개선한다.

## 결과 요약

SullyChen 공개 주행 데이터(63,825프레임)로 9개 변형을 각각 15에폭 학습했다. 조향 1.0은 핸들 90°이고, 모든 값은 낮을수록 좋다.

| 실험 | 바꾼 것 | 파라미터 | 테스트 MAE | 곡선 MAE |
|---|---|---|---|---|
| `baseline` | 원본 PilotNet | 252,219 | 0.0686 | 0.0897 |
| `stack3` | + BatchNorm + 프레임 3장 쌓기 | 256,291 | 0.0525 | 0.0641 |
| **`stack3_huber`** | stack3 + Huber 손실 | 256,291 | **0.0451** | 0.0609 |
| `stack3_huber_slim` | stack3_huber + 가벼운 헤드 | 145,773 | 0.0453 | **0.0536** |

- 프레임 3장 쌓기와 Huber 손실을 같이 쓴 `stack3_huber`가 기준선보다 테스트 MAE가 약 34% 낮다.
- `stack3_huber_slim`은 파라미터를 43% 줄이고도 정확도가 같은 수준이다. 보드에서 큰 FC 헤드가 문제가 될 때 쓸 대체 모델이다.
- GAP 꼬리(`gap`)와 큰 입력 해상도(`res96`)는 기준선보다 나빴다.

9개 전체 표, 지표 정의, 실험 조건, 해석할 때 주의할 점은 [`Experiment_Results.md`](Experiment_Results.md)에 있다. 이 값들은 녹화된 주행에 대한 개루프 평가이고, 시드 하나로 한 번씩만 돌린 결과다. INT8 정확도와 NPU 지연은 아직 측정하지 않았다.

## 구조

```
pilotnet/
  model.py              PilotNet 및 변형 (BatchNorm, 프레임 쌓기, GAP/slim 꼬리)
  experiments.py        이름 붙인 실험 9개
  data.py               CSV 읽기, 세션 단위 분할, 전처리, 곡선 가중 샘플링
  losses.py             MSE / Huber / 가중 MSE, 평가 지표
  train.py              학습 + 평가 CLI
  export.py             ONNX 내보내기, 출력 평활(SteeringSmoother)
  report.py             실험 결과 비교표 생성
  convert_sullychen.py  SullyChen 데이터를 학습용 CSV로 변환
scripts/                Google Colab 실행·모니터링, 결과 페이지 생성
tests/                  pytest 테스트
results/                지표(metrics_all.json), 프레임별 예측(preds.csv), 비교표
```

## 실행

Python 3.10 이상.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest
```

데이터 준비 ([SullyChen driving-datasets](https://github.com/SullyChen/driving-datasets) 2018-07-01 판):

```bash
python -m pilotnet.convert_sullychen <data.txt와 이미지가 있는 폴더> data/drive.csv
```

학습 (실험 결과와 같은 분할·ROI):

```bash
python -m pilotnet.train stack3_huber \
  --csv data/drive.csv --out runs \
  --val s006 s013 s019 --test s003 s010 s017 \
  --epochs 15 --roi 0 106 455 256 --cache
```

ONNX 내보내기와 비교표:

```bash
python -m pilotnet.export stack3_huber --run-dir runs
python -m pilotnet.report --run-dir runs --out results/experiments.md
```

실험 이름은 `pilotnet/experiments.py`에 있다: `baseline`, `bn`, `gap`, `stack3`, `res96`, `huber`, `weighted`, `stack3_huber`, `stack3_huber_slim`.

## 관련 문서

- [`CNN_Model_Research.md`](CNN_Model_Research.md): 모델 선정 근거
- [`PilotNet_Modifications.md`](PilotNet_Modifications.md): NPU 제약 아래 수정안과 그 이유
- [`Experiment_Results.md`](Experiment_Results.md): 실험 결과 전체와 다음 단계

## 다음 단계

1. 시드 여러 개로 주요 실험을 반복해 차이가 유지되는지 확인한다.
2. 프로젝트 환경(ETS2) 주행 데이터를 수집해 같은 실험을 다시 돌린다.
3. Telechips 툴킷으로 ONNX를 변환해 INT8 정확도와 NPU 지연을 측정한다. 9채널 입력이 변환되는지부터 확인한다.
