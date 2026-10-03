"""PilotNet and its NPU-friendly variants, all built from one config."""
from dataclasses import dataclass

import torch
from torch import nn

# (out_channels, kernel, stride) for the five convolutions of the NVIDIA paper.
_CONVS = [(24, 5, 2), (36, 5, 2), (48, 5, 2), (64, 3, 1), (64, 3, 1)]


@dataclass(frozen=True)
class PilotNetConfig:
    in_frames: int = 1
    input_hw: tuple[int, int] = (66, 200)
    use_bn: bool = False
    tail: str = "flatten"  # "flatten" or "gap"


class PilotNet(nn.Module):
    def __init__(self, cfg: PilotNetConfig):
        super().__init__()
        if cfg.tail not in ("flatten", "gap"):
            raise ValueError(f"unknown tail {cfg.tail!r}; use 'flatten' or 'gap'")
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
        else:
            was_training = self.features.training
            self.features.eval()
            with torch.no_grad():
                flat = self.features(torch.zeros(1, 3 * cfg.in_frames, *cfg.input_hw)).numel()
            self.features.train(was_training)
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
