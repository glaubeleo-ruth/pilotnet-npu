import csv

import pytest
from PIL import Image


@pytest.fixture
def synthetic_csv(tmp_path):
    """3 sessions x 8 solid-colour 120x320 frames; pixel value = session*50 + frame_idx."""
    frames = tmp_path / "frames"
    frames.mkdir()
    csv_path = tmp_path / "drive.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["session", "frame_idx", "path", "steering"])
        for s in range(3):
            for k in range(8):
                v = s * 50 + k
                name = f"frames/s{s}_{k:03d}.png"
                Image.new("RGB", (320, 120), (v, v, v)).save(tmp_path / name)
                w.writerow([f"s{s}", k, name, (k - 4) / 4 * 0.8])
    return csv_path
