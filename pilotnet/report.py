"""Collect each experiment's metrics.json into one markdown comparison table."""
import argparse
import json
from pathlib import Path

from pilotnet.experiments import EXPERIMENTS

HEADER = ["실험", "파라미터", "검증 MAE", "테스트 MAE", "테스트 MAE (곡선)", "테스트 MSE",
          "INT8 MAE", "NPU 지연 (ms)", "차선 유지 시간"]
BOARD_COLUMNS = 3  # the last three columns are filled in by hand on the board


def _num(v) -> str:
    return "" if v is None else f"{v:.4f}"


def build_table(run_dir: Path) -> str:
    lines = ["| " + " | ".join(HEADER) + " |", "|" + " --- |" * len(HEADER)]
    for name in EXPERIMENTS:
        path = Path(run_dir) / name / "metrics.json"
        if not path.exists():
            continue
        m = json.loads(path.read_text())
        cells = [name, f"{m['params']:,}", _num(m["val_mae"]), _num(m["test_mae"]),
                 _num(m["test_mae_curve"]), _num(m["test_mse"])] + [""] * BOARD_COLUMNS
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(build_table(a.run_dir) + "\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
