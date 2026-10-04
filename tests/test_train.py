import json
from pilotnet.experiments import EXPERIMENTS
from pilotnet.train import run

def test_experiment_names():
    assert set(EXPERIMENTS) == {"baseline", "bn", "gap", "stack3", "res96", "huber", "weighted", "stack3_huber", "stack3_huber_slim"}
    combo = EXPERIMENTS["stack3_huber"]
    assert combo.model == EXPERIMENTS["stack3"].model and combo.loss == "huber"
    slim = EXPERIMENTS["stack3_huber_slim"]
    assert slim.loss == "huber" and slim.model.tail == "slim" and slim.model.in_frames == 3 and slim.model.use_bn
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

def test_metrics_record_how_the_run_was_made(synthetic_csv, tmp_path):
    m = run("res96", synthetic_csv, tmp_path, ["s1"], ["s2"], epochs=1, batch_size=4,
            seed=7, roi=(0, 40, 320, 120), device="cpu")
    assert m["roi"] == [0, 40, 320, 120] and m["input_hw"] == [96, 288] and m["in_frames"] == 1
    assert m["seed"] == 7 and m["epochs"] == 1
    assert m["val_sessions"] == ["s1"] and m["test_sessions"] == ["s2"]

import math, pytest
from pilotnet import train as train_mod

def test_zero_epochs_rejected(synthetic_csv, tmp_path):
    with pytest.raises(ValueError, match="epochs"):
        run("baseline", synthetic_csv, tmp_path, ["s1"], ["s2"], epochs=0, device="cpu")

def test_diverged_run_fails_clearly(synthetic_csv, tmp_path):
    with pytest.raises(RuntimeError, match="finite"):
        run("baseline", synthetic_csv, tmp_path, ["s1"], ["s2"], epochs=1, batch_size=4,
            lr=float("inf"), device="cpu")
    assert not (tmp_path / "baseline" / "metrics.json").exists()

def test_nan_test_metrics_written_as_null(synthetic_csv, tmp_path, monkeypatch):
    real = train_mod._evaluate
    calls = []
    def fake(model, loader, device):                 # validation is real; the final test pass is NaN
        calls.append(1)
        m = real(model, loader, device)
        return m if len(calls) == 1 else {**m, "mae": math.nan, "mse": math.nan}
    monkeypatch.setattr(train_mod, "_evaluate", fake)
    run("baseline", synthetic_csv, tmp_path, ["s1"], ["s2"], epochs=1, batch_size=4, device="cpu")
    text = (tmp_path / "baseline" / "metrics.json").read_text()
    assert "NaN" not in text
    saved = json.loads(text)
    assert saved["test_mae"] is None and saved["test_mse"] is None
