"""Export a trained experiment to fixed-shape ONNX, and smooth steering at inference."""
import argparse
import math
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from pilotnet.experiments import EXPERIMENTS
from pilotnet.model import PilotNet, PilotNetConfig

OPSET = 13
PARITY_TOL = 1e-4


def export_onnx(model: PilotNet, cfg: PilotNetConfig, path: Path) -> float:
    """Write `path` (batch 1, fixed size) and return max |onnx - pytorch| on one random input."""
    model = model.cpu().eval()  # eval so BatchNorm uses running stats and folds into Conv
    x = torch.randn(1, 3 * cfg.in_frames, *cfg.input_hw, generator=torch.Generator().manual_seed(0))
    torch.onnx.export(model, (x,), str(path), opset_version=OPSET, do_constant_folding=True,
                      input_names=["image"], output_names=["steering"], dynamo=False)
    with torch.no_grad():
        expected = model(x).numpy()
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    got = session.run(["steering"], {"image": x.numpy()})[0]
    err = float(np.abs(got - expected).max())
    if err > PARITY_TOL:
        raise RuntimeError(f"ONNX output differs from PyTorch by {err:.2e} (limit {PARITY_TOL:.0e})")
    return err


class SteeringSmoother:
    """Exponential moving average of raw model outputs, clamped to the steering range.

    The state itself is clamped so a burst of out-of-range outputs cannot wind it up,
    and non-finite outputs are ignored so one NaN cannot lock the steering.
    """

    def __init__(self, alpha: float = 0.5):
        self.alpha = alpha
        self._state: float | None = None

    def update(self, raw: float) -> float:
        if not math.isfinite(raw):
            return 0.0 if self._state is None else self._state
        value = raw if self._state is None else self.alpha * raw + (1 - self.alpha) * self._state
        self._state = max(-1.0, min(1.0, value))
        return self._state


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=list(EXPERIMENTS))
    p.add_argument("--run-dir", type=Path, required=True)
    a = p.parse_args()
    cfg = EXPERIMENTS[a.name].model
    model = PilotNet(cfg)
    model.load_state_dict(torch.load(a.run_dir / a.name / "model.pt", map_location="cpu"))
    out = a.run_dir / a.name / "model.onnx"
    err = export_onnx(model, cfg, out)
    print(f"wrote {out} (max abs diff vs PyTorch {err:.2e})")


if __name__ == "__main__":
    main()
