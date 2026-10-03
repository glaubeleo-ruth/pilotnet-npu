"""Printed on the Colab VM: progress of the experiment driver (see scripts/watch_colab.sh)."""
import json, subprocess, time, os, re
names = ["baseline", "bn", "gap", "stack3", "res96", "huber", "weighted"]
out = "/content/runs"
log = open(f"{out}/log.txt").read() if os.path.exists(f"{out}/log.txt") else ""
done = "DONE" in log
print(f"=== PilotNet experiments on Colab  ({time.strftime('%H:%M:%S')} UTC) ===")
running = None
for n in names:
    p = f"{out}/{n}/metrics.json"
    if os.path.exists(p):
        m = json.load(open(p))
        secs = re.search(rf"{n} ok in (\d+)s", log)
        t = f"{secs.group(1):>4}s" if secs else "     "
        print(f"  [done]    {n:<9} {t}  test MAE {m['test_mae']:.4f}  curve MAE {m['test_mae_curve']:.4f}  val MAE {m['val_mae']:.4f}  best epoch {m['best_epoch']}/{m['epochs']}")
    elif f"{n} FAILED" in log:
        print(f"  [FAILED]  {n}")
    elif running is None and not done:
        running = n
        print(f"  [running] {n}")
    else:
        print(f"  [waiting] {n}")
g = subprocess.run("nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip()
p = subprocess.run("pgrep -f driver.py | head -1 | xargs -r ps -o etime=,rss= -p", shell=True, capture_output=True, text=True).stdout.split()
print(f"driver running for {p[0]}, RAM {int(p[1])/1e6:.1f} GB, GPU {g}" if len(p) == 2 else f"driver not running, GPU {g}")
print("ALL DONE - results in /content/runs/experiments.md" if done else "(per-epoch progress is not logged; a line fills in when each experiment finishes)")
if "FAILED" in log:
    print(log[log.index("FAILED") - 20:][:800])
