"""Detached job for a fresh Colab VM: fetch data, run the named experiments, log progress.

Usage on the VM: python colab_job.py stack3_huber [more names]
Expects /content/pilotnet.tgz (code) and optionally /content/runs_prev.tgz (earlier results).
"""
import json, subprocess, sys, time, traceback
from pathlib import Path

OUT = Path("/content/runs")
def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr)[-600:]
def log(msg):
    OUT.mkdir(exist_ok=True)
    with open(OUT / "log.txt", "a") as f:
        f.write(f"{time.strftime('%H:%M:%S')} {msg}\n")

try:
    sh("mkdir -p /content/proj /content/data && cd /content/proj && tar xzf /content/pilotnet.tgz")
    if Path("/content/runs_prev.tgz").exists():
        sh("cd /content && tar xzf runs_prev.tgz")
    log("setup: code unpacked; installing onnx")
    sh("pip install -q onnx onnxruntime")
    if not Path("/content/data/drive.csv").exists():
        log("setup: downloading dataset")
        sh("cd /content/data && gdown -q 1PZWa6H0i1PCH9zuYcIh5Ouk_p-9Gh58B && unzip -q -o 07012018.zip && rm 07012018.zip && cp data.txt data/data.txt")
        sys.path.insert(0, "/content/proj")
        from pilotnet.convert_sullychen import convert
        log("setup: converted " + json.dumps(convert("/content/data/data", "/content/data/drive.csv")))
    sys.path.insert(0, "/content/proj")
    import torch
    from pilotnet.experiments import EXPERIMENTS
    from pilotnet.train import run
    from pilotnet.export import export_onnx
    from pilotnet.model import PilotNet
    from pilotnet.report import build_table
    VAL, TEST = ["s006", "s013", "s019"], ["s003", "s010", "s017"]
    ROI = (0, 106, 455, 256)
    for name in sys.argv[1:]:
        t0 = time.time()
        try:
            log(f"{name} started")
            m = run(name, Path("/content/data/drive.csv"), OUT, VAL, TEST, epochs=15, roi=ROI, device="cuda", cache=True)
            cfg = EXPERIMENTS[name].model
            model = PilotNet(cfg); model.load_state_dict(torch.load(OUT / name / "model.pt", map_location="cpu"))
            err = export_onnx(model, cfg, OUT / name / "model.onnx")
            log(f"{name} ok in {time.time()-t0:.0f}s onnx_err={err:.1e} " + json.dumps(m))
        except Exception:
            log(f"{name} FAILED in {time.time()-t0:.0f}s\n{traceback.format_exc()}")
    (OUT / "experiments.md").write_text(build_table(OUT) + "\n")
    log("JOB DONE")
except Exception:
    log("JOB FAILED\n" + traceback.format_exc())
