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
COLUMNS = ("session", "frame_idx", "path", "steering")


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
        reader = csv.DictReader(f)
        missing = [c for c in COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{csv_path.name}: missing column(s) {missing}; expected {list(COLUMNS)}")
        # start=1: the header is row 0, so the first data row is row 1.
        for n, rec in enumerate(reader, start=1):
            try:
                steering = float(rec["steering"])
                frame_idx = int(rec["frame_idx"])
            except (TypeError, ValueError) as e:
                raise ValueError(f"{csv_path.name} row {n}: {e}") from None
            if not math.isfinite(steering) or not -1.0 <= steering <= 1.0:
                raise ValueError(f"{csv_path.name} row {n}: steering {rec['steering']!r} is outside -1..1")
            rows.append(Row(rec["session"], frame_idx, csv_path.parent / rec["path"], steering))
    rows.sort(key=lambda r: (r.session, r.frame_idx))
    for a, b in zip(rows, rows[1:]):
        if (a.session, a.frame_idx) == (b.session, b.frame_idx):
            raise ValueError(f"{csv_path.name}: duplicate frame {a.frame_idx} in session {a.session!r}")
    return rows


def split_by_session(rows: list[Row], val_sessions: list[str], test_sessions: list[str]):
    """Return (train, val, test), keeping every session whole."""
    both = set(val_sessions) & set(test_sessions)
    if both:
        raise ValueError(f"sessions in both val and test: {sorted(both)}")
    unknown = (set(val_sessions) | set(test_sessions)) - {r.session for r in rows}
    if unknown:
        raise ValueError(f"sessions not in the CSV: {sorted(unknown)}")
    val = [r for r in rows if r.session in val_sessions]
    test = [r for r in rows if r.session in test_sessions]
    train = [r for r in rows if r.session not in val_sessions and r.session not in test_sessions]
    for name, part in (("train", train), ("val", val), ("test", test)):
        if not part:
            raise ValueError(f"{name} split is empty; check the session names")
    return train, val, test


def preprocess(img: Image.Image, input_hw: tuple[int, int], roi: Roi | None) -> torch.Tensor:
    """Crop to the ROI, resize to (H, W), scale to -0.5..0.5.

    Inference and INT8 calibration must reproduce this exactly: same ROI, and an
    antialiased bilinear downscale (PIL's BILINEAR), not plain bilinear sampling.
    """
    if roi is not None:
        img = img.crop(roi)
    h, w = input_hw
    img = img.convert("RGB").resize((w, h), Image.BILINEAR)
    x = torch.from_numpy(np.asarray(img, dtype=np.float32)).permute(2, 0, 1)
    return x / 255.0 - 0.5


class DrivingDataset(Dataset):
    def __init__(self, rows: list[Row], in_frames: int = 1,
                 input_hw: tuple[int, int] = (66, 200), roi: Roi | None = None,
                 cache: bool = False):
        missing = [r.path for r in rows if not r.path.exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} image(s) missing, first: {missing[0]}")
        self.rows, self.in_frames, self.input_hw, self.roi = rows, in_frames, input_hw, roi
        # Optional in-memory cache of preprocessed frames: decode each image once, not every epoch.
        self._cache: dict[int, torch.Tensor] | None = {} if cache else None
        # Index of the first row of each contiguous run, so stacks never cross a
        # session boundary or a gap in frame_idx (dropped or removed frames).
        self._start = []
        for i, r in enumerate(rows):
            prev = rows[i - 1] if i else None
            contiguous = prev is not None and prev.session == r.session and prev.frame_idx + 1 == r.frame_idx
            self._start.append(self._start[-1] if contiguous else i)

    def __len__(self) -> int:
        return len(self.rows)

    def _frame(self, i: int) -> torch.Tensor:
        if self._cache is not None and i in self._cache:
            return self._cache[i]
        with Image.open(self.rows[i].path) as img:
            x = preprocess(img, self.input_hw, self.roi)
        if self._cache is not None:
            self._cache[i] = x
        return x

    def __getitem__(self, i: int):
        # Oldest frame first; the opening frames of a run repeat its first frame.
        idxs = [max(i - back, self._start[i]) for back in range(self.in_frames - 1, -1, -1)]
        x = torch.cat([self._frame(j) for j in idxs])
        return x, torch.tensor([self.rows[i].steering], dtype=torch.float32)


def sampler_weights(rows: list[Row], straight_thresh: float = 0.05, curve_weight: float = 3.0) -> list[float]:
    return [curve_weight if abs(r.steering) > straight_thresh else 1.0 for r in rows]
