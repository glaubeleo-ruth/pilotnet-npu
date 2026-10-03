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
