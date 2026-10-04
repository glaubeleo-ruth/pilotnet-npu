"""Run on the Colab VM after the driver finishes: per-frame predictions and a replay video.

Writes /content/runs/viz/preds.csv (test sessions, one column per experiment),
clip.json (which frames the video shows) and replay.mp4.
"""
import csv, json, subprocess, sys
from pathlib import Path
sys.path.insert(0, "/content/proj")
import cv2, numpy as np, torch
from torch.utils.data import DataLoader
from pilotnet.data import DrivingDataset, read_rows, split_by_session
from pilotnet.experiments import EXPERIMENTS
from pilotnet.model import PilotNet

RUNS, VIZ = Path("/content/runs"), Path("/content/runs/viz")
VIZ.mkdir(exist_ok=True)
VAL, TEST = ["s006", "s013", "s019"], ["s003", "s010", "s017"]
ROI = (0, 106, 455, 256)
CLIP = 800  # frames, about 40 s

_, _, test_rows = split_by_session(read_rows(Path("/content/data/drive.csv")), VAL, TEST)
names = [n for n in EXPERIMENTS if (RUNS / n / "model.pt").exists()]
preds = {}
for n in names:
    cfg = EXPERIMENTS[n].model
    model = PilotNet(cfg); model.load_state_dict(torch.load(RUNS / n / "model.pt", map_location="cpu"))
    model = model.cuda().eval()
    loader = DataLoader(DrivingDataset(test_rows, cfg.in_frames, cfg.input_hw, ROI), batch_size=256, num_workers=4)
    with torch.no_grad():
        preds[n] = torch.cat([model(x.cuda()).cpu() for x, _ in loader]).squeeze(1).clamp(-1, 1).numpy()
    print(n, "predicted", len(preds[n]))

with open(VIZ / "preds.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["session", "frame_idx", "truth"] + names)
    for i, r in enumerate(test_rows):
        w.writerow([r.session, r.frame_idx, f"{r.steering:.4f}"] + [f"{preds[n][i]:.4f}" for n in names])

# Pick the CLIP-frame window (inside one session) with the most steering activity.
truth = np.array([r.steering for r in test_rows])
best, start = -1.0, 0
for s in range(0, len(test_rows) - CLIP, 50):
    if test_rows[s].session != test_rows[s + CLIP - 1].session:
        continue
    score = np.abs(truth[s:s + CLIP]).mean()
    if score > best:
        best, start = score, s
json.dump({"session": test_rows[start].session, "start_frame": test_rows[start].frame_idx, "frames": CLIP,
           "start_index": start}, open(VIZ / "clip.json", "w"))

# Replay video: road frame on top, one steering bar per row below (truth first).
COLORS = {"truth": (255, 255, 255)}
PALETTE = [(240, 174, 106), (176, 199, 82), (85, 180, 230), (159, 122, 242), (240, 143, 171), (92, 214, 163), (120, 155, 201), (43, 146, 255), (200, 200, 120)]
for n, c in zip(names, PALETTE):
    COLORS[n] = c
W, FH, ROWH = 910, 512, 34
H = FH + ROWH * (len(names) + 1) + 16
raw = str(VIZ / "raw.mp4")
out = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"mp4v"), 20, (W, H))
for i in range(start, start + CLIP):
    canvas = np.full((H, W, 3), 24, np.uint8)
    frame = cv2.resize(cv2.imread(str(test_rows[i].path)), (W, FH))
    cv2.rectangle(frame, (ROI[0] * 2, ROI[1] * 2), (ROI[2] * 2 - 1, ROI[3] * 2 - 1), (0, 200, 255), 1)
    canvas[:FH] = frame
    for k, n in enumerate(["truth"] + names):
        y = FH + 12 + k * ROWH
        v = float(truth[i]) if n == "truth" else float(preds[n][i])
        cx, half = 520, 340
        cv2.putText(canvas, n, (12, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS[n], 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (cx - half, y + 6), (cx + half, y + 24), (70, 70, 70), 1)
        cv2.line(canvas, (cx, y + 2), (cx, y + 28), (120, 120, 120), 1)
        x = int(cx + v * half)
        cv2.rectangle(canvas, (min(cx, x), y + 8), (max(cx, x), y + 22), COLORS[n], -1)
        cv2.putText(canvas, f"{v:+.2f}", (cx + half + 10, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    out.write(canvas)
out.release()
r = subprocess.run(f"ffmpeg -y -loglevel error -i {raw} -vcodec libx264 -pix_fmt yuv420p -crf 26 {VIZ / 'replay.mp4'} && rm {raw}",
                   shell=True, capture_output=True, text=True)
print("ffmpeg:", r.returncode, r.stderr[-300:])
print("VIZ DONE", [(p.name, p.stat().st_size) for p in VIZ.iterdir()])
