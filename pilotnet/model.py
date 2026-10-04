"""PilotNet and its NPU-friendly variants, all built from one config."""
from dataclasses import dataclass

import torch
from torch import nn

# (out_channels, kernel, stride) for the five convolutions of the NVIDIA paper.
_CONVS = [(24, 5, 2), (36, 5, 2), (48, 5, 2), (64, 3, 1), (64, 3, 1)]
_SLIM_CH, _SLIM_FC = 16, 32  # "slim" tail: 1x1 conv to 16 channels, then FC 32 -> 1


@dataclass(frozen=True)
class PilotNetConfig:
    in_frames: int = 1
    input_hw: tuple[int, int] = (66, 200)
    use_bn: bool = False
    tail: str = "flatten"  # "flatten", "gap" or "slim"


class PilotNet(nn.Module):
    def __init__(self, cfg: PilotNetConfig):
        super().__init__()
        if cfg.tail not in ("flatten", "gap", "slim"):
            raise ValueError(f"unknown tail {cfg.tail!r}; use 'flatten', 'gap' or 'slim'")
        layers: list[nn.Module] = []
        in_ch = 3 * cfg.in_frames
        for out_ch, k, s in _CONVS:
            layers.append(nn.Conv2d(in_ch, out_ch, k, stride=s))
            if cfg.use_bn:
                layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.ReLU())
            in_ch = out_ch
        self.features = nn.Sequential(*layers)

        if cfg.tail == "gap":
            self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(in_ch, 1))
            return

        was_training = self.features.training
        self.features.eval()
        with torch.no_grad():
            cells = self.features(torch.zeros(1, 3 * cfg.in_frames, *cfg.input_hw)).numel() // in_ch
        self.features.train(was_training)

        if cfg.tail == "slim":
            # Squeeze channels with a 1x1 conv but keep every spatial cell, so the head
            # still reads horizontal position (which the GAP tail throws away).
            squeeze: list[nn.Module] = [nn.Conv2d(in_ch, _SLIM_CH, 1)]
            if cfg.use_bn:
                squeeze.append(nn.BatchNorm2d(_SLIM_CH))
            self.head = nn.Sequential(
                *squeeze, nn.ReLU(),
                nn.Flatten(),
                nn.Linear(_SLIM_CH * cells, _SLIM_FC), nn.ReLU(),
                nn.Linear(_SLIM_FC, 1),
            )
        else:
            flat = in_ch * cells
            self.head = nn.Sequential(
                nn.Flatten(),
                nn.Linear(flat, 100), nn.ReLU(),
                nn.Linear(100, 50), nn.ReLU(),
                nn.Linear(50, 10), nn.ReLU(),
                nn.Linear(10, 1),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
