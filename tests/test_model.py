import pytest, torch
from pilotnet.model import PilotNet, PilotNetConfig, count_params

@pytest.mark.parametrize("cfg, n_params", [
    (PilotNetConfig(), 252_219),
    (PilotNetConfig(use_bn=True), 252_691),
    (PilotNetConfig(tail="gap"), 131_413),
    (PilotNetConfig(in_frames=3), 255_819),
    (PilotNetConfig(in_frames=3, use_bn=True, tail="slim"), 145_773),
    (PilotNetConfig(tail="slim"), 141_669),
])
def test_param_counts(cfg, n_params):
    assert count_params(PilotNet(cfg)) == n_params

@pytest.mark.parametrize("cfg", [
    PilotNetConfig(),
    PilotNetConfig(in_frames=3, use_bn=True, tail="gap"),
    PilotNetConfig(input_hw=(96, 288), tail="gap"),
    PilotNetConfig(in_frames=3, use_bn=True, tail="slim"),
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
