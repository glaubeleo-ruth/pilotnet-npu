import pytest
from PIL import Image
from pilotnet.convert_sullychen import convert
from pilotnet.data import read_rows

def make(tmp_path, lines):
    src = tmp_path / "data"
    src.mkdir()
    for line in lines:
        Image.new("RGB", (8, 8)).save(src / line.split()[0])
    (src / "data.txt").write_text("\n".join(lines) + "\n")
    return src

def test_normalises_and_clips_angle(tmp_path):
    src = make(tmp_path, ["0.jpg 45.0,2018-07-01 17:09:44:900",
                          "1.jpg -200.0,2018-07-01 17:09:44:950"])
    stats = convert(src, tmp_path / "drive.csv")
    rows = read_rows(tmp_path / "drive.csv")
    assert [r.steering for r in rows] == [0.5, -1.0]          # 90 degrees = full scale
    assert rows[0].path == src / "0.jpg" and stats["clipped"] == 1 and stats["frames"] == 2

def test_time_gap_starts_new_session(tmp_path):
    src = make(tmp_path, ["0.jpg 0.0,2018-07-01 17:09:44:000",
                          "1.jpg 0.0,2018-07-01 17:09:44:050",
                          "2.jpg 0.0,2018-07-01 17:09:50:000",   # 5.95 s later
                          "3.jpg 0.0,2018-07-01 17:09:50:050"])
    stats = convert(src, tmp_path / "drive.csv")
    rows = read_rows(tmp_path / "drive.csv")
    assert [(r.session, r.frame_idx) for r in rows] == [("s000", 0), ("s000", 1), ("s001", 0), ("s001", 1)]
    assert stats["sessions"] == 2

def test_long_run_is_chunked(tmp_path):
    lines = [f"{i}.jpg 0.0,2018-07-01 17:09:44:{i * 50:03d}" for i in range(7)]
    convert(make(tmp_path, lines), tmp_path / "drive.csv", chunk_frames=3)
    rows = read_rows(tmp_path / "drive.csv")
    assert [r.session for r in rows] == ["s000"] * 3 + ["s001"] * 3 + ["s002"]
    assert [r.frame_idx for r in rows] == [0, 1, 2, 0, 1, 2, 0]

def test_missing_image_is_skipped_and_breaks_session(tmp_path):
    lines = [f"{i}.jpg 0.0,2018-07-01 17:09:44:{i * 50:03d}" for i in range(4)]
    src = make(tmp_path, lines)
    (src / "1.jpg").unlink()
    stats = convert(src, tmp_path / "drive.csv")
    rows = read_rows(tmp_path / "drive.csv")
    assert [(r.session, r.path.name) for r in rows] == [("s000", "0.jpg"), ("s001", "2.jpg"), ("s001", "3.jpg")]
    assert stats["missing_images"] == 1

def test_bad_line_reports_line_number(tmp_path):
    src = make(tmp_path, ["0.jpg 0.0,2018-07-01 17:09:44:000"])
    (src / "data.txt").write_text("0.jpg 0.0,2018-07-01 17:09:44:000\n0.jpg oops\n")
    with pytest.raises(ValueError, match="line 2"):
        convert(src, tmp_path / "drive.csv")

def test_unpadded_milliseconds_do_not_split_sessions(tmp_path):
    # The real file writes 11 ms as ":11", not ":011".
    src = make(tmp_path, ["0.jpg 0.0,2018-07-01 17:09:44:972",
                          "1.jpg 0.0,2018-07-01 17:09:45:11",
                          "2.jpg 0.0,2018-07-01 17:09:45:72",
                          "3.jpg 0.0,2018-07-01 17:09:45:132"])   # read as 0.132 s after 0.72 s if misparsed
    stats = convert(src, tmp_path / "drive.csv")
    assert stats["sessions"] == 1 and stats["frames"] == 4
