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

def test_null_curve_mae_is_blank(tmp_path):
    write(tmp_path, "baseline", test_mae_curve=None)
    row = build_table(tmp_path).splitlines()[2]
    assert row.startswith("| baseline | 252,219 | 0.0500 | 0.0612 |  | 0.0100 |")
