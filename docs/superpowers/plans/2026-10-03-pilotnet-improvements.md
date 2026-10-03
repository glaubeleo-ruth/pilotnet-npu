# PilotNet 성능 향상 대안 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** PilotNet 기준선과 수정안(BatchNorm, GAP 꼬리, 프레임 쌓기, 해상도 조정, 손실 함수 변경)을 같은 조건에서 학습·평가·ONNX 내보내기 할 수 있는 실험 코드를 만든다.

**Architecture:** 설정 하나(`PilotNetConfig`)로 모든 모델 변형을 만들고, 이름 붙은 실험 목록(`EXPERIMENTS`)이 모델·데이터·손실 조합을 고정한다. 학습 스크립트는 실험 이름만 받아 체크포인트와 지표 JSON을 남기고, 보고 스크립트가 그 JSON들을 비교표로 만든다. NPU 변환과 실측은 보드가 필요하므로 이 계획의 범위 밖이며, 여기서는 고정 입력 ONNX 파일까지 만든다.

**Tech Stack:** Python 3.10+, PyTorch, ONNX (opset 13), onnxruntime, NumPy, Pillow, pytest

**Spec:** `PilotNet_Modifications.md` (배경: `CNN_Model_Research.md`)

## Global Constraints

- 모델에 쓰는 연산은 Conv2d, BatchNorm2d, ReLU, Flatten, AdaptiveAvgPool2d(1), Linear 뿐이다. SE 블록, hard-swish, 어텐션, RNN/LSTM, tanh 출력은 쓰지 않는다.
- 모델 출력은 활성화 없는 `(N, 1)` 실수이며, 조향 범위 −1…1 로 자르는 일은 후처리에서 한다.
- 정규화(`x / 255 − 0.5`)는 모델 밖 전처리에서 한다.
- 기본 입력은 높이 66 × 너비 200, RGB 3채널이다. 해상도 수정안은 96 × 288 이다.
- 프레임 쌓기는 3프레임(9채널)이다.
- ONNX 는 고정 입력 크기, 배치 1, opset 13 으로 내보낸다.
- 학습/검증/테스트 분할은 프레임 단위가 아니라 주행 세션 단위로 한다.
- 수평 뒤집기 증강은 쓰지 않는다.
- 범위 밖(후속 계획): 지식 증류, 보조 출력, QAT, 잔차 연결, NPU 컴파일과 실측.

## Review Focus

1. 프레임 쌓기가 세션 경계를 넘는 경우 — 세션의 첫 프레임은 이전 세션 프레임이 아니라 자기 자신을 반복해 채워야 한다. (Task 2)
2. CSV 에 적힌 이미지 파일이 없는 경우 — 학습 도중이 아니라 데이터셋 생성 시점에 빠진 경로를 알려주며 실패해야 한다. (Task 2)
3. 조향값이 −1…1 밖이거나 숫자가 아닌 행 — 조용히 학습에 들어가지 않고 행 번호와 함께 실패해야 한다. (Task 2)
4. 세션이 너무 적어 검증 또는 테스트 분할이 비는 경우 — 빈 로더로 학습을 시작하지 않고 명확한 오류를 내야 한다. (Task 2)
5. BatchNorm 모델을 학습 모드로 내보내는 경우 — 내보내기 함수가 스스로 `eval()` 로 바꿔야 하며, ONNX 출력이 PyTorch 출력과 일치해야 한다. (Task 5)

---

## File Structure

| 파일 | 책임 |
|---|---|
| `pilotnet/model.py` | `PilotNetConfig`, `PilotNet`, `count_params` |
| `pilotnet/data.py` | CSV 읽기와 검증, 세션 분할, 전처리, 프레임 쌓기, 균형 샘플링 가중치 |
| `pilotnet/losses.py` | 손실 함수 생성과 평가 지표 |
| `pilotnet/experiments.py` | 이름 붙은 실험 설정 목록 |
| `pilotnet/train.py` | 학습 CLI: 실험 하나를 돌리고 체크포인트와 지표 JSON 저장 |
| `pilotnet/export.py` | ONNX 내보내기와 일치 검증, 조향 후처리(`SteeringSmoother`) |
| `pilotnet/report.py` | 지표 JSON 들을 `results/experiments.md` 표로 정리 |
| `tests/` | 위 파일마다 `test_<이름>.py`, 공용 합성 데이터는 `tests/conftest.py` |
| `requirements.txt` | 의존성 |

데이터 CSV 형식 (열 이름 고정): `session,frame_idx,path,steering`
- `session`: 주행 세션 이름 (문자열)
- `frame_idx`: 세션 안에서 0부터 증가하는 정수
- `path`: CSV 파일 위치 기준 상대 경로의 이미지
- `steering`: −1.0 … 1.0 실수 (왼쪽 음수)

---

### Task 1: 모델 변형 (`PilotNetConfig`, `PilotNet`)

**Files:**
- Create: `requirements.txt`, `pilotnet/__init__.py`, `pilotnet/model.py`
- Test: `tests/test_model.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class PilotNetConfig: in_frames: int = 1; input_hw: tuple[int, int] = (66, 200); use_bn: bool = False; tail: str = "flatten"` (`tail` 은 `"flatten"` 또는 `"gap"`)
  - `class PilotNet(nn.Module)`: `__init__(self, cfg: PilotNetConfig)`, `forward(x: Tensor[N, 3*in_frames, H, W]) -> Tensor[N, 1]`
  - `count_params(model: nn.Module) -> int`

- [ ] **Step 1: `requirements.txt` 작성**

```
torch
onnx
onnxruntime
numpy
pillow
pytest
```

- [ ] **Step 2: 실패하는 테스트 작성**

```python
import pytest, torch
from pilotnet.model import PilotNet, PilotNetConfig, count_params

@pytest.mark.parametrize("cfg, n_params", [
    (PilotNetConfig(), 252_219),
    (PilotNetConfig(use_bn=True), 252_691),
    (PilotNetConfig(tail="gap"), 131_413),
    (PilotNetConfig(in_frames=3), 255_819),
])
def test_param_counts(cfg, n_params):
    assert count_params(PilotNet(cfg)) == n_params

@pytest.mark.parametrize("cfg", [
    PilotNetConfig(),
    PilotNetConfig(in_frames=3, use_bn=True, tail="gap"),
    PilotNetConfig(input_hw=(96, 288), tail="gap"),
])
def test_output_shape(cfg):
    h, w = cfg.input_hw
    y = PilotNet(cfg).eval()(torch.zeros(2, 3 * cfg.in_frames, h, w))
    assert y.shape == (2, 1)

def test_only_allowed_ops():
    allowed = (torch.nn.Conv2d, torch.nn.BatchNorm2d, torch.nn.ReLU, torch.nn.Flatten,
               torch.nn.AdaptiveAvgPool2d, torch.nn.Linear, torch.nn.Sequential, PilotNet)
    m = PilotNet(PilotNetConfig(in_frames=3, use_bn=True, tail="gap"))
    assert all(isinstance(mod, allowed) for mod in m.modules())

def test_bad_tail_rejected():
    with pytest.raises(ValueError):
        PilotNet(PilotNetConfig(tail="lstm"))
```

- [ ] **Step 3: 테스트 실패 확인**

Run: `pytest tests/test_model.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'pilotnet'`

- [ ] **Step 4: `pilotnet/model.py` 구현**

고정 값:
- 합성곱 5개: (24, 5×5, stride 2), (36, 5×5, stride 2), (48, 5×5, stride 2), (64, 3×3, stride 1), (64, 3×3, stride 1), 모두 padding 0, bias 유지, 뒤에 ReLU. `use_bn=True` 면 합성곱과 ReLU 사이에 BatchNorm2d.
- `tail="flatten"`: Flatten → Linear(flat, 100) → ReLU → Linear(100, 50) → ReLU → Linear(50, 10) → ReLU → Linear(10, 1). `flat` 은 `input_hw` 로 더미 텐서를 흘려 구한다 (66×200 이면 1152).
- `tail="gap"`: AdaptiveAvgPool2d(1) → Flatten → Linear(64, 1).

- [ ] **Step 5: 테스트 통과 확인**

Run: `pytest tests/test_model.py -v`
Expected: PASS (9개)

- [ ] **Step 6: Commit**

```bash
git add requirements.txt pilotnet/__init__.py pilotnet/model.py tests/test_model.py
git commit -m "feat: configurable PilotNet variants"
```

---

### Task 2: 데이터 (`pilotnet/data.py`)

**Files:**
- Create: `pilotnet/data.py`, `tests/conftest.py`
- Test: `tests/test_data.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class Row: session: str; frame_idx: int; path: Path; steering: float`
  - `read_rows(csv_path: Path) -> list[Row]` — 경로는 CSV 위치 기준으로 풀고, 세션·frame_idx 순으로 정렬한다.
  - `split_by_session(rows: list[Row], val_sessions: list[str], test_sessions: list[str]) -> tuple[list[Row], list[Row], list[Row]]` — (train, val, test)
  - `class DrivingDataset(torch.utils.data.Dataset)`: `__init__(self, rows: list[Row], in_frames: int = 1, input_hw: tuple[int, int] = (66, 200), roi: tuple[int, int, int, int] | None = None)`; `__getitem__(i) -> tuple[Tensor[3*in_frames, H, W] float32, Tensor[1] float32]`. `roi` 는 원본 프레임의 (left, top, right, bottom) 픽셀이고 None 이면 전체.
  - `preprocess(img: PIL.Image.Image, input_hw, roi) -> Tensor[3, H, W]` — ROI 자르기 → 크기 변경(bilinear) → `x / 255 − 0.5`. 추론 코드도 이 함수를 쓴다.
  - `sampler_weights(rows: list[Row], straight_thresh: float = 0.05, curve_weight: float = 3.0) -> list[float]` — `abs(steering) > straight_thresh` 인 행은 `curve_weight`, 나머지는 1.0.
  - `tests/conftest.py` 의 fixture `synthetic_csv(tmp_path) -> Path`: 세션 3개(`s0`, `s1`, `s2`), 세션당 8프레임, 120×320 RGB PNG. 각 프레임은 단색이며 픽셀 값은 `세션번호*50 + frame_idx`, 조향은 `(frame_idx − 4) / 4 * 0.8`.

- [ ] **Step 1: `tests/conftest.py` 에 `synthetic_csv` fixture 작성**

- [ ] **Step 2: 실패하는 테스트 작성**

```python
import csv, pytest, torch
from pilotnet.data import read_rows, split_by_session, DrivingDataset, sampler_weights

def test_read_rows_sorted(synthetic_csv):
    rows = read_rows(synthetic_csv)
    assert len(rows) == 24
    assert [(r.session, r.frame_idx) for r in rows[:2]] == [("s0", 0), ("s0", 1)]

def test_split_has_no_session_overlap(synthetic_csv):
    tr, va, te = split_by_session(read_rows(synthetic_csv), ["s1"], ["s2"])
    assert {r.session for r in tr} == {"s0"} and {r.session for r in va} == {"s1"} and {r.session for r in te} == {"s2"}

def test_empty_split_rejected(synthetic_csv):
    with pytest.raises(ValueError, match="empty"):
        split_by_session(read_rows(synthetic_csv), ["s0", "s1", "s2"], [])
    with pytest.raises(ValueError, match="empty"):
        split_by_session(read_rows(synthetic_csv), [], ["s2"])

def test_item_shape_and_range(synthetic_csv):
    x, y = DrivingDataset(read_rows(synthetic_csv))[0]
    assert x.shape == (3, 66, 200) and y.shape == (1,)
    assert x.dtype == torch.float32 and -0.5 <= x.min() and x.max() <= 0.5

def test_roi_and_resolution(synthetic_csv):
    x, _ = DrivingDataset(read_rows(synthetic_csv), input_hw=(96, 288), roi=(0, 40, 320, 120))[0]
    assert x.shape == (3, 96, 288)

def test_stack_order_is_oldest_first(synthetic_csv):
    ds = DrivingDataset(read_rows(synthetic_csv), in_frames=3)
    x, y = ds[2]                                  # s0 frame 2 -> frames 0,1,2
    vals = [round((x[c, 0, 0].item() + 0.5) * 255) for c in (0, 3, 6)]
    assert vals == [0, 1, 2] and x.shape == (9, 66, 200)
    assert y.item() == pytest.approx((2 - 4) / 4 * 0.8)

def test_stack_does_not_cross_session(synthetic_csv):
    ds = DrivingDataset(read_rows(synthetic_csv), in_frames=3)
    x, _ = ds[8]                                  # s1 frame 0 -> repeated three times
    vals = [round((x[c, 0, 0].item() + 0.5) * 255) for c in (0, 3, 6)]
    assert vals == [50, 50, 50]

def test_missing_image_fails_at_construction(synthetic_csv):
    rows = read_rows(synthetic_csv)
    rows[5].path.unlink()
    with pytest.raises(FileNotFoundError, match=rows[5].path.name):
        DrivingDataset(rows)

@pytest.mark.parametrize("bad", ["1.5", "nan", "abc"])
def test_bad_steering_rejected(synthetic_csv, bad):
    lines = synthetic_csv.read_text().splitlines()
    cols = lines[3].split(","); cols[3] = bad; lines[3] = ",".join(cols)
    synthetic_csv.write_text("\n".join(lines))
    with pytest.raises(ValueError, match="row 3"):
        read_rows(synthetic_csv)

def test_sampler_weights(synthetic_csv):
    w = sampler_weights(read_rows(synthetic_csv)[:8])
    assert w[4] == 1.0 and w[0] == 3.0          # frame 4 steering 0.0, frame 0 steering -0.8
```

- [ ] **Step 3: 테스트 실패 확인**

Run: `pytest tests/test_data.py -v`
Expected: FAIL, `ImportError`

- [ ] **Step 4: `pilotnet/data.py` 구현**

`read_rows` 의 오류 메시지는 헤더를 0번으로 센 CSV 행 번호를 `row N` 형태로 담는다. `split_by_session` 은 train·val·test 중 하나라도 비면 어느 분할이 비었는지 담아 `ValueError("... empty ...")` 를 낸다.

- [ ] **Step 5: 테스트 통과 확인**

Run: `pytest tests/test_data.py -v`
Expected: PASS (12개)

- [ ] **Step 6: Commit**

```bash
git add pilotnet/data.py tests/conftest.py tests/test_data.py
git commit -m "feat: session-split driving dataset with frame stacking"
```

---

### Task 3: 손실 함수와 지표 (`pilotnet/losses.py`)

**Files:**
- Create: `pilotnet/losses.py`
- Test: `tests/test_losses.py`

**Interfaces:**
- Produces:
  - `make_loss(name: str) -> Callable[[Tensor, Tensor], Tensor]` — `name` 은 `"mse"`, `"huber"`, `"weighted_mse"`.
  - `steering_metrics(pred: Tensor[N, 1], target: Tensor[N, 1], curve_thresh: float = 0.1) -> dict[str, float]` — 키 `mae`, `mse`, `mae_curve`, `n_curve`.

- [ ] **Step 1: 실패하는 테스트 작성**

```python
import math, pytest, torch
from pilotnet.losses import make_loss, steering_metrics

P = torch.tensor([[0.0], [0.5], [1.0]])
T = torch.tensor([[0.0], [0.0], [0.0]])

def test_mse():
    assert make_loss("mse")(P, T).item() == pytest.approx((0.25 + 1.0) / 3)

def test_huber_delta():
    # delta = 0.5: |e|<=0.5 -> 0.5*e^2 ; else 0.5*(|e|-0.25)
    assert make_loss("huber")(P, T).item() == pytest.approx((0.125 + 0.375) / 3)

def test_weighted_mse_weights_by_target():
    t = torch.tensor([[0.0], [1.0]]); p = torch.tensor([[0.1], [0.9]])
    # w = 1 + 4*|t| -> [1, 5]; mean(w * e^2) = (0.01 + 0.05) / 2
    assert make_loss("weighted_mse")(p, t).item() == pytest.approx(0.03)

def test_unknown_loss_rejected():
    with pytest.raises(ValueError):
        make_loss("l1")

def test_metrics():
    m = steering_metrics(torch.tensor([[0.0], [0.4]]), torch.tensor([[0.05], [0.5]]))
    assert m["mae"] == pytest.approx(0.075) and m["mae_curve"] == pytest.approx(0.1) and m["n_curve"] == 1

def test_metrics_without_curves():
    m = steering_metrics(torch.zeros(2, 1), torch.zeros(2, 1))
    assert m["n_curve"] == 0 and math.isnan(m["mae_curve"])
```

- [ ] **Step 2: 테스트 실패 확인**

Run: `pytest tests/test_losses.py -v`
Expected: FAIL, `ImportError`

- [ ] **Step 3: `pilotnet/losses.py` 구현**

고정 값: Huber 의 delta 는 0.5, `weighted_mse` 의 가중치는 `1 + 4 * |target|`.

- [ ] **Step 4: 테스트 통과 확인**

Run: `pytest tests/test_losses.py -v`
Expected: PASS (6개)

- [ ] **Step 5: Commit**

```bash
git add pilotnet/losses.py tests/test_losses.py
git commit -m "feat: steering losses and metrics"
```

---

### Task 4: 실험 목록과 학습 CLI

**Files:**
- Create: `pilotnet/experiments.py`, `pilotnet/train.py`
- Test: `tests/test_train.py`

**Interfaces:**
- Consumes: `PilotNetConfig`, `PilotNet`, `count_params` (Task 1); `read_rows`, `split_by_session`, `DrivingDataset`, `sampler_weights` (Task 2); `make_loss`, `steering_metrics` (Task 3)
- Produces:
  - `@dataclass(frozen=True) class Experiment: model: PilotNetConfig; loss: str = "mse"`
  - `EXPERIMENTS: dict[str, Experiment]`
  - `run(name: str, csv_path: Path, out_dir: Path, val_sessions: list[str], test_sessions: list[str], epochs: int = 30, batch_size: int = 64, lr: float = 1e-3, seed: int = 0, roi: tuple[int, int, int, int] | None = None, device: str = "auto") -> dict` — `out_dir/<name>/model.pt` (state_dict) 와 `out_dir/<name>/metrics.json` 을 쓰고 지표 dict 를 반환한다.
  - CLI: `python -m pilotnet.train <name> --csv <path> --out <dir> --val s1 --test s2 [--epochs N] [--roi L T R B] [--device cpu|cuda|mps|auto]`
  - `metrics.json` 키: `experiment`, `params`, `val_mae`, `test_mae`, `test_mse`, `test_mae_curve`, `best_epoch`

실험 목록 (각 수정이 직전 기준 대비 하나만 바뀌도록 고정):

| 이름 | 모델 설정 | 손실 | 비교 대상 |
|---|---|---|---|
| `baseline` | 기본값 | mse | — |
| `bn` | `use_bn=True` | mse | baseline |
| `gap` | `use_bn=True, tail="gap"` | mse | bn |
| `stack3` | `use_bn=True, in_frames=3` | mse | bn |
| `res96` | `use_bn=True, tail="gap", input_hw=(96, 288)` | mse | gap |
| `huber` | `use_bn=True` | huber | bn |
| `weighted` | `use_bn=True` | weighted_mse | bn |

`res96` 이 GAP 꼬리를 쓰는 이유: 96×288 에서 flatten 꼬리는 flat 크기가 9,280 이 되어 파라미터가 약 106만으로 늘어난다. 해상도 효과만 보려면 꼬리 크기가 입력에 무관한 `gap` 과 비교해야 한다.

- [ ] **Step 1: 실패하는 테스트 작성**

```python
import json
from pilotnet.experiments import EXPERIMENTS
from pilotnet.train import run

def test_experiment_names():
    assert set(EXPERIMENTS) == {"baseline", "bn", "gap", "stack3", "res96", "huber", "weighted"}
    assert EXPERIMENTS["res96"].model.input_hw == (96, 288) and EXPERIMENTS["res96"].model.tail == "gap"
    assert EXPERIMENTS["stack3"].model.in_frames == 3 and EXPERIMENTS["huber"].loss == "huber"

def test_run_writes_checkpoint_and_metrics(synthetic_csv, tmp_path):
    m = run("stack3", synthetic_csv, tmp_path, ["s1"], ["s2"], epochs=2, batch_size=4)
    d = tmp_path / "stack3"
    assert (d / "model.pt").exists()
    saved = json.loads((d / "metrics.json").read_text())
    assert saved == m and saved["experiment"] == "stack3" and saved["params"] == 256_291
    assert {"val_mae", "test_mae", "test_mse", "test_mae_curve", "best_epoch"} <= set(saved)

def test_run_is_deterministic(synthetic_csv, tmp_path):
    a = run("baseline", synthetic_csv, tmp_path / "a", ["s1"], ["s2"], epochs=1, batch_size=4, device="cpu")
    b = run("baseline", synthetic_csv, tmp_path / "b", ["s1"], ["s2"], epochs=1, batch_size=4, device="cpu")
    assert a["test_mae"] == b["test_mae"]
```

(`stack3` 의 파라미터 256,291 = 프레임 쌓기 255,819 + BatchNorm 472.)

- [ ] **Step 2: 테스트 실패 확인**

Run: `pytest tests/test_train.py -v`
Expected: FAIL, `ImportError`

- [ ] **Step 3: `pilotnet/experiments.py`, `pilotnet/train.py` 구현**

고정 사항: 옵티마이저 Adam, weight decay 1e-4. 학습 로더는 `sampler_weights` 로 만든 `WeightedRandomSampler` 를 쓴다. 매 에폭 검증 MAE 를 재고, 가장 낮은 에폭의 가중치를 저장한다(조기 종료 대신 최고 체크포인트 보존). 테스트 지표는 그 가중치로 한 번만 잰다. 재현성을 위해 `seed` 로 torch, numpy, 샘플러 generator 를 고정하고 `num_workers=0` 으로 돈다. `device="auto"` 는 cuda, mps, cpu 순으로 고르며, 재현성 보장은 `device="cpu"` 일 때만 요구한다.

- [ ] **Step 4: 테스트 통과 확인**

Run: `pytest tests/test_train.py -v`
Expected: PASS (3개)

- [ ] **Step 5: Commit**

```bash
git add pilotnet/experiments.py pilotnet/train.py tests/test_train.py
git commit -m "feat: named experiments and training CLI"
```

---

### Task 5: ONNX 내보내기와 조향 후처리 (`pilotnet/export.py`)

**Files:**
- Create: `pilotnet/export.py`
- Test: `tests/test_export.py`

**Interfaces:**
- Consumes: `PilotNet`, `PilotNetConfig` (Task 1); `EXPERIMENTS` (Task 4)
- Produces:
  - `export_onnx(model: PilotNet, cfg: PilotNetConfig, path: Path) -> float` — opset 13, 입력 이름 `image`, 출력 이름 `steering`, 고정 크기 `(1, 3*in_frames, H, W)` 로 내보내고, onnxruntime 출력과 PyTorch 출력의 최대 절대 오차를 반환한다. 오차가 1e-4 를 넘으면 `RuntimeError`.
  - `class SteeringSmoother`: `__init__(self, alpha: float = 0.5)`, `update(raw: float) -> float` — 지수 이동 평균 후 −1…1 로 자른 값. 첫 호출은 입력을 그대로(자른 뒤) 반환.
  - CLI: `python -m pilotnet.export <name> --run-dir <out_dir>` — `<out_dir>/<name>/model.pt` 를 읽어 `<out_dir>/<name>/model.onnx` 를 쓴다.

- [ ] **Step 1: 실패하는 테스트 작성**

```python
import onnx, pytest, torch
from pilotnet.model import PilotNet, PilotNetConfig
from pilotnet.export import export_onnx, SteeringSmoother

@pytest.mark.parametrize("cfg", [
    PilotNetConfig(),
    PilotNetConfig(in_frames=3, use_bn=True),
    PilotNetConfig(use_bn=True, tail="gap", input_hw=(96, 288)),
])
def test_export_matches_pytorch(cfg, tmp_path):
    model = PilotNet(cfg).train()                 # exported from train mode on purpose
    with torch.no_grad():                          # give BatchNorm non-trivial running stats
        model(torch.randn(8, 3 * cfg.in_frames, *cfg.input_hw))
    err = export_onnx(model, cfg, tmp_path / "m.onnx")
    assert err < 1e-4
    g = onnx.load(tmp_path / "m.onnx").graph
    dims = [d.dim_value for d in g.input[0].type.tensor_type.shape.dim]
    assert dims == [1, 3 * cfg.in_frames, *cfg.input_hw]
    assert g.input[0].name == "image" and g.output[0].name == "steering"

def test_exported_graph_has_no_batchnorm(tmp_path):
    cfg = PilotNetConfig(use_bn=True)
    export_onnx(PilotNet(cfg), cfg, tmp_path / "m.onnx")
    ops = {n.op_type for n in onnx.load(tmp_path / "m.onnx").graph.node}
    assert "BatchNormalization" not in ops and ops <= {"Conv", "Relu", "Flatten", "Gemm", "GlobalAveragePool", "Reshape"}

def test_smoother():
    s = SteeringSmoother(alpha=0.5)
    assert s.update(1.0) == 1.0
    assert s.update(0.0) == pytest.approx(0.5)
    assert SteeringSmoother().update(3.0) == 1.0
```

- [ ] **Step 2: 테스트 실패 확인**

Run: `pytest tests/test_export.py -v`
Expected: FAIL, `ImportError`

- [ ] **Step 3: `pilotnet/export.py` 구현**

`export_onnx` 는 내보내기 전에 `model.eval()` 을 호출하고 `torch.onnx.export(..., opset_version=13, do_constant_folding=True)` 를 쓴다. eval 모드와 상수 접기로 BatchNorm 이 Conv 에 합쳐진다. 일치 검증 입력은 고정 시드의 난수 텐서 하나다.

- [ ] **Step 4: 테스트 통과 확인**

Run: `pytest tests/test_export.py -v`
Expected: PASS (5개)

- [ ] **Step 5: Commit**

```bash
git add pilotnet/export.py tests/test_export.py
git commit -m "feat: ONNX export with parity check and steering smoother"
```

---

### Task 6: 비교표 생성 (`pilotnet/report.py`)

**Files:**
- Create: `pilotnet/report.py`
- Test: `tests/test_report.py`

**Interfaces:**
- Consumes: `metrics.json` 형식 (Task 4)
- Produces:
  - `build_table(run_dir: Path) -> str` — `run_dir/*/metrics.json` 을 모아 마크다운 표 문자열을 만든다. 행 순서는 `EXPERIMENTS` 의 순서, 없는 실험은 건너뛴다.
  - CLI: `python -m pilotnet.report --run-dir <out_dir> --out results/experiments.md`

표의 열 (이 순서): `실험 | 파라미터 | 검증 MAE | 테스트 MAE | 테스트 MAE (곡선) | 테스트 MSE | INT8 MAE | NPU 지연 (ms) | 차선 유지 시간`. 뒤의 세 열은 보드에서 손으로 채우는 칸이므로 비워 둔다. 숫자는 소수 넷째 자리까지, 파라미터는 천 단위 쉼표.

- [ ] **Step 1: 실패하는 테스트 작성**

```python
import json
from pilotnet.report import build_table

def write(d, name, **kw):
    (d / name).mkdir()
    base = dict(experiment=name, params=252219, val_mae=0.05, test_mae=0.0612345,
                test_mse=0.01, test_mae_curve=0.1, best_epoch=3)
    (d / name / "metrics.json").write_text(json.dumps({**base, **kw}))

def test_table_rows_and_order(tmp_path):
    write(tmp_path, "huber"); write(tmp_path, "baseline")
    lines = build_table(tmp_path).splitlines()
    assert lines[0].startswith("| 실험 | 파라미터 | 검증 MAE | 테스트 MAE |")
    assert lines[2].startswith("| baseline | 252,219 | 0.0500 | 0.0612 |")
    assert lines[3].startswith("| huber |") and len(lines) == 4
    assert lines[2].endswith("|  |  |  |")

def test_empty_dir(tmp_path):
    assert len(build_table(tmp_path).splitlines()) == 2
```

- [ ] **Step 2: 테스트 실패 확인**

Run: `pytest tests/test_report.py -v`
Expected: FAIL, `ImportError`

- [ ] **Step 3: `pilotnet/report.py` 구현**

- [ ] **Step 4: 전체 테스트 통과 확인**

Run: `pytest -v`
Expected: PASS (전체 37개)

- [ ] **Step 5: Commit**

```bash
git add pilotnet/report.py tests/test_report.py
git commit -m "feat: experiment comparison table"
```

---

## 실제 데이터로 돌리는 순서 (코드 완성 후, 사람이 수행)

1. ETS2 주행 데이터를 CSV 형식에 맞춰 수집한다. 세션을 최소 5개 이상으로 나누고, 검증·테스트용 세션은 학습에 쓰지 않은 도로로 잡는다.
2. `python -m pilotnet.train baseline --csv data/drive.csv --out runs --val <세션> --test <세션>` 을 돌리고, 같은 인자로 나머지 6개 실험을 돌린다.
3. `python -m pilotnet.export <name> --run-dir runs` 로 ONNX 를 만든다.
4. `python -m pilotnet.report --run-dir runs --out results/experiments.md` 로 표를 만든다.
5. Telechips 툴킷으로 각 ONNX 를 변환해 INT8 MAE, NPU 지연, 차선 유지 시간을 표의 빈 칸에 채운다.
