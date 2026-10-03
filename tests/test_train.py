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

def test_metrics_record_how_the_run_was_made(synthetic_csv, tmp_path):
    m = run("res96", synthetic_csv, tmp_path, ["s1"], ["s2"], epochs=1, batch_size=4,
            seed=7, roi=(0, 40, 320, 120), device="cpu")
    assert m["roi"] == [0, 40, 320, 120] and m["input_hw"] == [96, 288] and m["in_frames"] == 1
    assert m["seed"] == 7 and m["epochs"] == 1
    assert m["val_sessions"] == ["s1"] and m["test_sessions"] == ["s2"]
