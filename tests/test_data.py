import pytest, torch
from pilotnet.data import read_rows, split_by_session, DrivingDataset, sampler_weights

def test_read_rows_sorted(synthetic_csv):
    rows = read_rows(synthetic_csv)
    assert len(rows) == 24
    assert [(r.session, r.frame_idx) for r in rows[:2]] == [("s0", 0), ("s0", 1)]

def test_split_has_no_session_overlap(synthetic_csv):
    tr, va, te = split_by_session(read_rows(synthetic_csv), ["s1"], ["s2"])
    assert {r.session for r in tr} == {"s0"} and {r.session for r in va} == {"s1"} and {r.session for r in te} == {"s2"}

def test_empty_split_rejected(synthetic_csv):
    with pytest.raises(ValueError, match="empty"):
        split_by_session(read_rows(synthetic_csv), ["s0", "s1", "s2"], [])
    with pytest.raises(ValueError, match="empty"):
        split_by_session(read_rows(synthetic_csv), [], ["s2"])

def test_item_shape_and_range(synthetic_csv):
    x, y = DrivingDataset(read_rows(synthetic_csv))[0]
    assert x.shape == (3, 66, 200) and y.shape == (1,)
    assert x.dtype == torch.float32 and -0.5 <= x.min() and x.max() <= 0.5

def test_roi_and_resolution(synthetic_csv):
    x, _ = DrivingDataset(read_rows(synthetic_csv), input_hw=(96, 288), roi=(0, 40, 320, 120))[0]
    assert x.shape == (3, 96, 288)

def test_stack_order_is_oldest_first(synthetic_csv):
    ds = DrivingDataset(read_rows(synthetic_csv), in_frames=3)
    x, y = ds[2]                                  # s0 frame 2 -> frames 0,1,2
    vals = [round((x[c, 0, 0].item() + 0.5) * 255) for c in (0, 3, 6)]
    assert vals == [0, 1, 2] and x.shape == (9, 66, 200)
    assert y.item() == pytest.approx((2 - 4) / 4 * 0.8)

def test_stack_does_not_cross_session(synthetic_csv):
    ds = DrivingDataset(read_rows(synthetic_csv), in_frames=3)
    x, _ = ds[8]                                  # s1 frame 0 -> repeated three times
    vals = [round((x[c, 0, 0].item() + 0.5) * 255) for c in (0, 3, 6)]
    assert vals == [50, 50, 50]

def test_missing_image_fails_at_construction(synthetic_csv):
    rows = read_rows(synthetic_csv)
    rows[5].path.unlink()
    with pytest.raises(FileNotFoundError, match=rows[5].path.name):
        DrivingDataset(rows)

@pytest.mark.parametrize("bad", ["1.5", "nan", "abc"])
def test_bad_steering_rejected(synthetic_csv, bad):
    lines = synthetic_csv.read_text().splitlines()
    cols = lines[3].split(","); cols[3] = bad; lines[3] = ",".join(cols)
    synthetic_csv.write_text("\n".join(lines))
    with pytest.raises(ValueError, match="row 3"):
        read_rows(synthetic_csv)

def test_sampler_weights(synthetic_csv):
    w = sampler_weights(read_rows(synthetic_csv)[:8])
    assert w[4] == 1.0 and w[0] == 3.0          # frame 4 steering 0.0, frame 0 steering -0.8

def _rewrite(csv_path, fn):
    lines = csv_path.read_text().splitlines()
    csv_path.write_text("\n".join(fn(lines)))

def test_stack_does_not_cross_frame_gap(synthetic_csv):
    # drop s0 frames 3 and 4: frame 5 must not be stacked with frames 1 and 2
    _rewrite(synthetic_csv, lambda ls: [l for l in ls if not l.startswith(("s0,3,", "s0,4,"))])
    ds = DrivingDataset(read_rows(synthetic_csv), in_frames=3)
    x, _ = ds[3]                                  # s0 frame 5, first after the gap
    assert [round((x[c, 0, 0].item() + 0.5) * 255) for c in (0, 3, 6)] == [5, 5, 5]
    x, _ = ds[4]                                  # s0 frame 6
    assert [round((x[c, 0, 0].item() + 0.5) * 255) for c in (0, 3, 6)] == [5, 5, 6]

def test_duplicate_frame_rejected(synthetic_csv):
    _rewrite(synthetic_csv, lambda ls: ls + [ls[2]])
    with pytest.raises(ValueError, match="duplicate"):
        read_rows(synthetic_csv)

def test_val_test_overlap_rejected(synthetic_csv):
    with pytest.raises(ValueError, match="both"):
        split_by_session(read_rows(synthetic_csv), ["s1"], ["s1"])

def test_unknown_session_rejected(synthetic_csv):
    with pytest.raises(ValueError, match="typo"):
        split_by_session(read_rows(synthetic_csv), ["s1", "typo"], ["s2"])

def test_missing_column_rejected(synthetic_csv):
    _rewrite(synthetic_csv, lambda ls: [ls[0].replace("steering", "steer")] + ls[1:])
    with pytest.raises(ValueError, match="steering"):
        read_rows(synthetic_csv)

def test_cache_serves_frames_without_rereading(synthetic_csv):
    rows = read_rows(synthetic_csv)
    ds = DrivingDataset(rows, in_frames=3, cache=True)
    first, _ = ds[2]
    for r in rows[:3]:
        r.path.unlink()                           # files gone: only the cache can answer
    again, _ = ds[2]
    assert torch.equal(first, again)

def test_without_cache_frames_are_reread(synthetic_csv):
    rows = read_rows(synthetic_csv)
    ds = DrivingDataset(rows)
    ds[0]
    rows[0].path.unlink()
    with pytest.raises(FileNotFoundError):
        ds[0]
