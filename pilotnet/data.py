"""Driving dataset: CSV rows, session-level splits, preprocessing and frame stacking."""
import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

Roi = tuple[int, int, int, int]  # (left, top, right, bottom) in source-frame pixels


@dataclass(frozen=True)
class Row:
    session: str
    frame_idx: int
    path: Path
    steering: float


def read_rows(csv_path: Path) -> list[Row]:
    """Read `session,frame_idx,path,steering`; paths resolve against the CSV's folder."""
    csv_path = Path(csv_path)
    rows = []
    with csv_path.open(newline="") as f:
        # start=1: the header is row 0, so the first data row is row 1.
        for n, rec in enumerate(csv.DictReader(f), start=1):
            try:
                steering = float(rec["steering"])
                frame_idx = int(rec["frame_idx"])
            except (TypeError, ValueError) as e:
                raise ValueError(f"{csv_path.name} row {n}: {e}") from None
            if not math.isfinite(steering) or not -1.0 <= steering <= 1.0:
                raise ValueError(f"{csv_path.name} row {n}: steering {rec['steering']!r} is outside -1..1")
            rows.append(Row(rec["session"], frame_idx, csv_path.parent / rec["path"], steering))
    rows.sort(key=lambda r: (r.session, r.frame_idx))
    return rows


def split_by_session(rows: list[Row], val_sessions: list[str], test_sessions: list[str]):
    """Return (train, val, test), keeping every session whole."""
    val = [r for r in rows if r.session in val_sessions]
    test = [r for r in rows if r.session in test_sessions]
    train = [r for r in rows if r.session not in val_sessions and r.session not in test_sessions]
    for name, part in (("train", train), ("val", val), ("test", test)):
        if not part:
            raise ValueError(f"{name} split is empty; check the session names")
    return train, val, test


def preprocess(img: Image.Image, input_hw: tuple[int, int], roi: Roi | None) -> torch.Tensor:
    """Crop to the ROI, resize to (H, W), scale to -0.5..0.5. Shared with inference."""
    if roi is not None:
        img = img.crop(roi)
    h, w = input_hw
    img = img.convert("RGB").resize((w, h), Image.BILINEAR)
    x = torch.from_numpy(np.asarray(img, dtype=np.float32)).permute(2, 0, 1)
    return x / 255.0 - 0.5


class DrivingDataset(Dataset):
    def __init__(self, rows: list[Row], in_frames: int = 1,
                 input_hw: tuple[int, int] = (66, 200), roi: Roi | None = None):
        missing = [r.path for r in rows if not r.path.exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} image(s) missing, first: {missing[0]}")
        self.rows, self.in_frames, self.input_hw, self.roi = rows, in_frames, input_hw, roi
        # Index of the first row of each row's session, so stacks never cross sessions.
        self._start = []
        for i, r in enumerate(rows):
            self._start.append(i if i == 0 or rows[i - 1].session != r.session else self._start[-1])

    def __len__(self) -> int:
        return len(self.rows)

    def _frame(self, i: int) -> torch.Tensor:
        with Image.open(self.rows[i].path) as img:
            return preprocess(img, self.input_hw, self.roi)

    def __getitem__(self, i: int):
        # Oldest frame first; a session's opening frames repeat its first frame.
        idxs = [max(i - back, self._start[i]) for back in range(self.in_frames - 1, -1, -1)]
        x = torch.cat([self._frame(j) for j in idxs])
        return x, torch.tensor([self.rows[i].steering], dtype=torch.float32)


def sampler_weights(rows: list[Row], straight_thresh: float = 0.05, curve_weight: float = 3.0) -> list[float]:
    return [curve_weight if abs(r.steering) > straight_thresh else 1.0 for r in rows]
