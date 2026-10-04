import onnx, pytest, torch
from pilotnet.model import PilotNet, PilotNetConfig
from pilotnet.export import export_onnx, SteeringSmoother

@pytest.mark.parametrize("cfg", [
    PilotNetConfig(),
    PilotNetConfig(in_frames=3, use_bn=True),
    PilotNetConfig(use_bn=True, tail="gap", input_hw=(96, 288)),
    PilotNetConfig(in_frames=3, use_bn=True, tail="slim"),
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

def test_smoother_ignores_non_finite_input():
    s = SteeringSmoother(alpha=0.5)
    assert s.update(float("nan")) == 0.0          # nothing valid seen yet
    assert s.update(0.4) == pytest.approx(0.4)
    assert s.update(float("nan")) == pytest.approx(0.4)
    assert s.update(float("inf")) == pytest.approx(0.4)
    assert s.update(0.0) == pytest.approx(0.2)

def test_smoother_does_not_wind_up():
    s = SteeringSmoother(alpha=0.5)
    for _ in range(3):
        assert s.update(50.0) == 1.0
    assert s.update(-0.2) == pytest.approx(0.4)   # from a clamped state of 1.0
