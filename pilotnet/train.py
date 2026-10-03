"""Train one named experiment; write its best checkpoint and metrics.json."""
import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from pilotnet.data import DrivingDataset, read_rows, sampler_weights, split_by_session
from pilotnet.experiments import EXPERIMENTS
from pilotnet.losses import make_loss, steering_metrics
from pilotnet.model import PilotNet, count_params

WEIGHT_DECAY = 1e-4


def _pick_device(device: str) -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def _evaluate(model, loader, device) -> dict[str, float]:
    model.eval()
    preds, targets = [], []
    for x, y in loader:
        preds.append(model(x.to(device)).cpu())
        targets.append(y)
    return steering_metrics(torch.cat(preds), torch.cat(targets))


def _json_number(v: float):
    # metrics.json must stay valid JSON, so NaN and infinity are written as null.
    return v if math.isfinite(v) else None


def run(name: str, csv_path: Path, out_dir: Path, val_sessions: list[str], test_sessions: list[str],
        epochs: int = 30, batch_size: int = 64, lr: float = 1e-3, seed: int = 0,
        roi: tuple[int, int, int, int] | None = None, device: str = "auto",
        cache: bool = False) -> dict:
    if epochs < 1:
        raise ValueError(f"epochs must be at least 1, got {epochs}")
    exp = EXPERIMENTS[name]
    cfg = exp.model
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = _pick_device(device)

    train_rows, val_rows, test_rows = split_by_session(read_rows(Path(csv_path)), val_sessions, test_sessions)

    def dataset(rows):
        return DrivingDataset(rows, cfg.in_frames, cfg.input_hw, roi, cache=cache)

    sampler = WeightedRandomSampler(sampler_weights(train_rows), num_samples=len(train_rows),
                                    replacement=True, generator=torch.Generator().manual_seed(seed))
    train_loader = DataLoader(dataset(train_rows), batch_size=batch_size, sampler=sampler, num_workers=0)
    val_loader = DataLoader(dataset(val_rows), batch_size=batch_size, num_workers=0)
    test_loader = DataLoader(dataset(test_rows), batch_size=batch_size, num_workers=0)

    model = PilotNet(cfg).to(dev)
    loss_fn = make_loss(exp.loss)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)

    best_mae, best_epoch, best_state = float("inf"), 0, None
    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            opt.zero_grad()
            loss_fn(model(x.to(dev)), y.to(dev)).backward()
            opt.step()
        val_mae = _evaluate(model, val_loader, dev)["mae"]
        if val_mae < best_mae:
            best_mae, best_epoch = val_mae, epoch
            best_state = copy.deepcopy(model.state_dict())

    if best_state is None:
        raise RuntimeError("validation MAE was never finite; training diverged (try a lower lr)")

    # Test metrics come from the best-validation weights, measured once.
    model.load_state_dict(best_state)
    test = _evaluate(model, test_loader, dev)
    metrics = {
        "experiment": name,
        "params": count_params(model),
        "val_mae": best_mae,
        "test_mae": _json_number(test["mae"]),
        "test_mse": _json_number(test["mse"]),
        "test_mae_curve": _json_number(test["mae_curve"]),
        "best_epoch": best_epoch,
        # How the run was made: inference and calibration must use the same roi and input size.
        "roi": list(roi) if roi else None,
        "input_hw": list(cfg.input_hw),
        "in_frames": cfg.in_frames,
        "seed": seed,
        "epochs": epochs,
        "val_sessions": list(val_sessions),
        "test_sessions": list(test_sessions),
    }

    run_dir = Path(out_dir) / name
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in best_state.items()}, run_dir / "model.pt")
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=list(EXPERIMENTS))
    p.add_argument("--csv", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--val", nargs="+", required=True, help="validation session names")
    p.add_argument("--test", nargs="+", required=True, help="test session names")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--roi", type=int, nargs=4, metavar=("L", "T", "R", "B"))
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p.add_argument("--cache", action="store_true", help="keep preprocessed frames in memory")
    a = p.parse_args()
    metrics = run(a.name, a.csv, a.out, a.val, a.test, epochs=a.epochs,
                  roi=tuple(a.roi) if a.roi else None, device=a.device, cache=a.cache)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
