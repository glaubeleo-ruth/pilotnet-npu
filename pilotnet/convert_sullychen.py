"""Convert the SullyChen driving dataset (2018 format) to this project's CSV.

Source lines look like `123.jpg -4.540000,2018-07-01 17:09:44:912`: the angle is the
steering-wheel angle in degrees. Its sign is kept as recorded.
"""
import argparse
import csv
import json
import os
from datetime import datetime, timedelta
from pathlib import Path

from pilotnet.data import COLUMNS

FULL_SCALE_DEG = 90.0   # wheel angle mapped to steering 1.0; larger angles are clipped
MAX_GAP_S = 1.0         # a longer pause between frames starts a new session
CHUNK_FRAMES = 3000     # long recordings are cut into sessions of at most this many frames


def _parse_stamp(stamp: str) -> datetime:
    # The last field is milliseconds without zero padding (":11" is 11 ms), so it
    # cannot go through %f, which would read it as 0.11 s.
    head, ms = stamp.rsplit(":", 1)
    return datetime.strptime(head, "%Y-%m-%d %H:%M:%S") + timedelta(milliseconds=int(ms))


def convert(src_dir: Path, out_csv: Path, full_scale_deg: float = FULL_SCALE_DEG,
            max_gap_s: float = MAX_GAP_S, chunk_frames: int = CHUNK_FRAMES) -> dict:
    """Write `out_csv` and return counts: frames, sessions, clipped, missing_images."""
    src_dir, out_csv = Path(src_dir), Path(out_csv)
    stats = {"frames": 0, "sessions": 0, "clipped": 0, "missing_images": 0}
    session, frame_idx, prev_time = -1, 0, None
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with (src_dir / "data.txt").open() as src, out_csv.open("w", newline="") as dst:
        writer = csv.writer(dst)
        writer.writerow(COLUMNS)
        for n, line in enumerate(src, start=1):
            if not line.strip():
                continue
            try:
                name, rest = line.split(maxsplit=1)
                angle_text, stamp = rest.strip().split(",", 1)
                angle = float(angle_text)
                time = _parse_stamp(stamp.strip())
            except ValueError as e:
                raise ValueError(f"{src_dir / 'data.txt'} line {n}: {e}") from None
            if not (src_dir / name).exists():
                # A dropped frame breaks continuity, so the next frame opens a new session.
                stats["missing_images"] += 1
                prev_time = None
                continue
            new_session = (prev_time is None or (time - prev_time).total_seconds() > max_gap_s
                           or (time - prev_time).total_seconds() < 0 or frame_idx >= chunk_frames)
            if new_session:
                session, frame_idx = session + 1, 0
            steering = angle / full_scale_deg
            if abs(steering) > 1.0:
                stats["clipped"] += 1
                steering = max(-1.0, min(1.0, steering))
            path = os.path.relpath(src_dir / name, out_csv.parent)
            writer.writerow([f"s{session:03d}", frame_idx, path, steering])
            frame_idx += 1
            prev_time = time
            stats["frames"] += 1
    stats["sessions"] = session + 1
    return stats


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src_dir", type=Path, help="folder holding data.txt and the images")
    p.add_argument("out_csv", type=Path)
    a = p.parse_args()
    print(json.dumps(convert(a.src_dir, a.out_csv), indent=2))


if __name__ == "__main__":
    main()
