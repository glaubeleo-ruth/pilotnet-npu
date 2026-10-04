"""Build results/experiment_results.html from results/preds.csv and results/clip.json."""
import csv, json
from pathlib import Path
import numpy as np

R = Path("results")
names = ["baseline", "bn", "gap", "stack3", "res96", "huber", "weighted", "stack3_huber", "stack3_huber_slim"]
rows = list(csv.DictReader(open(R / "preds.csv")))
clip = json.load(open(R / "clip.json"))
t = np.array([float(r["truth"]) for r in rows]); sess = np.array([r["session"] for r in rows])
same = sess[1:] == sess[:-1]
metrics = json.loads(Path(R / "metrics_all.json").read_text())
stats = []
for n in names:
    p = np.array([float(r[n]) for r in rows]); e = np.abs(p - t)
    stats.append(dict(name=n, mae=round(float(e.mean()), 4), curve=round(float(e[np.abs(t) > 0.1].mean()), 4),
                      jitter=round(float(np.abs(np.diff(p))[same].mean()), 4),
                      params=metrics[n]["params"], val=round(metrics[n]["val_mae"], 4), best=metrics[n]["best_epoch"]))
a, b = clip["start_index"], clip["start_index"] + clip["frames"]
series = {"truth": [round(float(v), 3) for v in t[a:b]]}
for n in names:
    series[n] = [round(float(r[n]), 3) for r in rows[a:b]]
data = dict(stats=stats, series=series, truthJitter=round(float(np.abs(np.diff(t))[same].mean()), 4), fps=20, clip=clip)

page = r'''<title>Steering Experiment Results</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Sans+Condensed:wght@600&display=swap">
<style>
/* Layout: one reading column; video, then the trace that follows it, then small-multiple bars and the table. */
:root {
  --bg:#f5f7f9; --panel:#ffffff; --fg:#17212b; --fg2:#4d5b69; --rule:#d5dce3; --grid:#e6ebf0; --accent:#0b6b8a; --accent-soft:#b9d6e0;
  --truth:#17212b; --baseline:#1f6fb5; --bn:#17806d; --gap:#b7791f; --stack3:#c2255c; --res96:#6b4bb0; --huber:#5c940d; --weighted:#8b5e3c; --stack3_huber:#d9480f; --stack3_huber_slim:#5c677d;
  --display:"IBM Plex Sans Condensed","Arial Narrow",sans-serif; --body:"IBM Plex Sans",system-ui,sans-serif; --mono:"IBM Plex Mono",ui-monospace,Menlo,monospace;
}
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg:#10161c; --panel:#18212a; --fg:#e6edf3; --fg2:#9fb0c0; --rule:#2c3945; --grid:#232e39; --accent:#5cc0e0; --accent-soft:#24495a;
  --truth:#e6edf3; --baseline:#6aaef0; --bn:#52c7b0; --gap:#e6b455; --stack3:#f27a9f; --res96:#ab8ff0; --huber:#a3d65c; --weighted:#c99b78; --stack3_huber:#ff922b; --stack3_huber_slim:#adb5bd; color-scheme:dark } }
:root[data-theme="dark"] {
  --bg:#10161c; --panel:#18212a; --fg:#e6edf3; --fg2:#9fb0c0; --rule:#2c3945; --grid:#232e39; --accent:#5cc0e0; --accent-soft:#24495a;
  --truth:#e6edf3; --baseline:#6aaef0; --bn:#52c7b0; --gap:#e6b455; --stack3:#f27a9f; --res96:#ab8ff0; --huber:#a3d65c; --weighted:#c99b78; --stack3_huber:#ff922b; --stack3_huber_slim:#adb5bd; color-scheme:dark }
body { background:var(--bg); color:var(--fg); font:16px/1.55 var(--body); }
main { max-width:54rem; margin:0 auto; padding-inline:1.25rem; padding-block:2.5rem 4rem; display:flex; flex-direction:column; gap:2.25rem; }
h1 { font:600 2.2rem/1.1 var(--display); margin:0; text-wrap:balance; }
h2 { font:600 1.45rem/1.2 var(--display); margin:0; padding-top:1.25rem; border-top:2px solid var(--fg); }
p { margin:0; max-width:42rem; }
.eyebrow { font:500 .78rem var(--mono); letter-spacing:.08em; text-transform:uppercase; color:var(--accent); }
.lead { font-size:1.1rem; }
.note { color:var(--fg2); font-size:.9rem; }
.stack { display:flex; flex-direction:column; gap:.9rem; }
video { width:100%; height:auto; border-radius:6px; border:1px solid var(--rule); background:#000; display:block; }
.panel { background:var(--panel); border:1px solid var(--rule); border-radius:6px; padding:.75rem; position:relative; }
.toggles { display:flex; flex-wrap:wrap; gap:.4rem; }
.toggles button { font:500 .8rem var(--mono); padding:.25rem .6rem; border-radius:3px; border:1.5px solid var(--rule); background:transparent; color:var(--fg2); cursor:pointer; display:inline-flex; align-items:center; gap:.4rem; }
.toggles button[aria-pressed="true"] { color:var(--fg); border-color:var(--fg2); }
.toggles button:focus-visible { outline:2px solid var(--accent); outline-offset:2px; }
.sw { width:14px; height:3px; border-radius:2px; display:inline-block; }
.toggles button[aria-pressed="false"] .sw { opacity:.3; }
svg { display:block; width:100%; height:auto; }
svg text { font:11px var(--mono); fill:var(--fg2); }
svg .lab { font:500 12px var(--body); fill:var(--fg); }
svg .val { font:11.5px var(--mono); fill:var(--fg); font-variant-numeric:tabular-nums; }
.tip { position:absolute; pointer-events:none; background:var(--panel); border:1px solid var(--fg2); border-radius:4px; padding:.4rem .55rem; font:11.5px var(--mono); color:var(--fg); line-height:1.5; white-space:nowrap; }
.multi { display:grid; grid-template-columns:repeat(auto-fit,minmax(15rem,1fr)); gap:.9rem; }
.multi h3 { font:600 .95rem var(--body); margin:0 0 .15rem; }
.multi .sub { font-size:.8rem; color:var(--fg2); margin-bottom:.4rem; }
.tw { overflow-x:auto; }
table { border-collapse:collapse; width:100%; font-size:.9rem; min-width:36rem; }
th { text-align:left; font:500 .72rem var(--mono); letter-spacing:.06em; text-transform:uppercase; color:var(--fg2); padding:.4rem .6rem; border-bottom:1.5px solid var(--fg); }
td { padding:.45rem .6rem; border-bottom:1px solid var(--rule); }
td.num, th.num { text-align:right; font-family:var(--mono); font-variant-numeric:tabular-nums; }
tr.best td { font-weight:600; }
ul { margin:0; padding-left:1.2rem; max-width:42rem; display:flex; flex-direction:column; gap:.3rem; }
code { font:.88em var(--mono); }
</style>
<main>
<header class="stack">
  <div class="eyebrow">PilotNet variants · SullyChen open data · 15 epochs, one seed</div>
  <h1>Three stacked frames with Huber loss gave the lowest steering error</h1>
  <p class="lead"><code>stack3_huber</code> reached a test MAE of 0.0451 against 0.0686 for the unmodified baseline, about a third lower, and was also best on curves. Frame stacking alone gave 0.0525 and Huber loss alone 0.0606. A slimmer head (<code>stack3_huber_slim</code>) matched it at 0.0453 with 43% fewer parameters. Global average pooling and the larger input both did worse than the baseline.</p>
  <p class="note">Open-loop only: every model watches the same recorded drive and its prediction is compared with the human driver. Nothing here shows a model actually driving. Each experiment ran once, so small gaps may be noise.</p>
</header>

<section class="stack">
  <h2>Replay: the human driver against nine models</h2>
  <p>About 40 seconds from test session s010, the stretch with the most steering. The top bar is the recorded steering; each bar below is one model's prediction on the same frame. The orange box marks the road crop the models see.</p>
  <video id="vid" controls preload="metadata" src="replay.mp4"></video>
</section>

<section class="stack">
  <h2>Steering over the same 40 seconds</h2>
  <p>Pick models to compare with the recorded steering. The vertical marker follows the video above.</p>
  <div class="toggles" id="toggles"></div>
  <div class="panel"><svg id="trace" viewBox="0 0 760 320" role="img" aria-label="Recorded steering and model predictions over the replay clip"></svg><div class="tip" id="tip" hidden></div></div>
</section>

<section class="stack">
  <h2>All nine models on the 9,000 test frames</h2>
  <div class="multi" id="multi"></div>
  <p class="note">Lower is better in all three. Jitter is the mean change in prediction between consecutive frames; the dashed line is the human driver's own value.</p>
  <div class="tw"><table id="tbl"></table></div>
</section>

<section class="stack">
  <h2>What each change did</h2>
  <div class="tw"><table>
    <thead><tr><th>Experiment</th><th>Changed</th><th>Compared with</th><th>Outcome</th></tr></thead>
    <tbody>
      <tr><td>bn</td><td>BatchNorm after each convolution</td><td>baseline</td><td>Similar test MAE and the least jitter, but worse on curves</td></tr>
      <tr><td>gap</td><td>Global average pooling tail</td><td>bn</td><td>Half the parameters; higher error and more jitter</td></tr>
      <tr><td>stack3</td><td>Three stacked frames as input</td><td>bn</td><td>Largest single gain: test MAE about 23% below baseline</td></tr>
      <tr><td>res96</td><td>96×288 input</td><td>gap</td><td>Worse than gap; tied to the pooling tail, so not resolution alone</td></tr>
      <tr><td>huber</td><td>Huber loss</td><td>bn</td><td>Small gain; best at the last epoch, so longer training may help</td></tr>
      <tr><td>weighted</td><td>Curve-weighted MSE</td><td>bn</td><td>Worse; it doubles up with the curve-weighted sampling</td></tr>
      <tr class="best"><td>stack3_huber</td><td>Three frames and Huber loss</td><td>stack3, huber</td><td>Gains add up: 14% below stack3 and 26% below huber</td></tr>
      <tr><td>stack3_huber_slim</td><td>Head replaced by a 1×1 convolution to 16 channels, then FC 32 → 1</td><td>stack3_huber</td><td>Same test MAE with 43% fewer parameters; better on curves, worse on validation</td></tr>
    </tbody>
  </table></div>
  <p class="note">No change brought jitter near the human driver's 0.0084, so the output still needs smoothing when it drives.</p>
</section>

<section class="stack">
  <h2>Setup</h2>
  <div class="tw"><table>
    <tbody>
      <tr><td>Data</td><td>SullyChen driving-datasets, 2018-07-01 release: 63,825 frames at 455×256 from one real-road drive of about an hour</td></tr>
      <tr><td>Sessions</td><td>22 sessions of 3,000 frames; validation s006, s013, s019; test s003, s010, s017</td></tr>
      <tr><td>Steering</td><td>Wheel angle divided by 90° and clipped to −1…1 (1.5% of frames clipped)</td></tr>
      <tr><td>Input</td><td>Bottom 150 rows of each frame, resized to 66×200 (96×288 for res96)</td></tr>
      <tr><td>Training</td><td>15 epochs, batch 64, Adam at 1e-3, weight decay 1e-4, seed 0, curve frames sampled 3× as often</td></tr>
      <tr><td>Hardware</td><td>Google Colab A100, about 4.5 to 6.7 minutes per experiment</td></tr>
      <tr><td>Export</td><td>All nine exported to fixed-shape ONNX (opset 13) matching PyTorch within 1e-7</td></tr>
    </tbody>
  </table></div>
</section>

<section class="stack">
  <h2>Next steps</h2>
  <ul>
    <li>Keep <code>stack3_huber</code> as the lead candidate, the unmodified baseline as its reference, and <code>stack3_huber_slim</code> as the fallback if the large head fails to convert or quantise.</li>
    <li>Repeat baseline, stack3, huber and stack3_huber with three or more seeds to see whether the gaps hold.</li>
    <li>Collect Euro Truck Simulator 2 data through the kit's camera and rerun all nine experiments on it.</li>
    <li>Convert the ONNX files with the Telechips toolkit and fill in INT8 error and NPU latency. Check first that the nine-channel input of the stacked models converts.</li>
    <li>Match the stacked frames' spacing to the board's inference rate; this data is about 20 frames per second.</li>
  </ul>
</section>

<section class="stack">
  <h2>How to read this</h2>
  <ul>
    <li><b>Data:</b> SullyChen 2018 dataset, 63,825 frames from one continuous real-road drive, cut into 22 sessions of 3,000 frames. Sessions s006, s013, s019 are validation and s003, s010, s017 are test.</li>
    <li><b>Same drive:</b> test sessions come from the same hour of driving as training, so they are not guaranteed to be unseen roads.</li>
    <li><b>Not the project's data:</b> this is real-road dashcam video, not a camera filming Euro Truck Simulator 2. The ranking may not carry over, and the final model must be retrained on collected data.</li>
    <li><b>Added afterwards:</b> <code>stack3_huber</code> and <code>stack3_huber_slim</code> were chosen after seeing the first seven results on these same test sessions, so their margins are somewhat optimistic.</li>
    <li><b>Confounded comparisons:</b> every experiment uses curve-weighted sampling, so <code>weighted</code> stacks loss weighting on top of it. <code>res96</code> uses the pooling tail and should be compared with <code>gap</code>, not <code>bn</code>.</li>
    <li><b>Zero readings:</b> the recorded steering drops to 0 for single frames in places. These look like gaps in the source recording and were not filtered; they raise every model's error slightly.</li>
    <li><b>Not measured yet:</b> INT8 accuracy, NPU latency and closed-loop lane keeping need the board.</li>
  </ul>
</section>
</main>
<script>
const D = __DATA__;
const NAMES = D.stats.map(s => s.name);
const css = n => `var(--${n})`;
const svgNS = "http://www.w3.org/2000/svg";
const el = (tag, attrs = {}, text) => { const e = document.createElementNS(svgNS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (text != null) e.textContent = text; return e; };

// ---- trace chart
const visible = new Set(["baseline", "stack3_huber"]);
const T = { w: 760, h: 320, l: 44, r: 16, t: 14, b: 34 };
const n = D.series.truth.length, dur = n / D.fps;
const X = i => T.l + (i / (n - 1)) * (T.w - T.l - T.r);
const Y = v => T.t + (1 - (v + 1) / 2) * (T.h - T.t - T.b);
const trace = document.getElementById("trace"), tip = document.getElementById("tip");
let cursorIdx = 0;
function drawTrace() {
  trace.replaceChildren();
  for (const v of [-1, -0.5, 0, 0.5, 1]) {
    trace.append(el("line", { x1: T.l, x2: T.w - T.r, y1: Y(v), y2: Y(v), stroke: v === 0 ? "var(--fg2)" : "var(--grid)", "stroke-width": 1 }));
    trace.append(el("text", { x: T.l - 6, y: Y(v) + 4, "text-anchor": "end" }, v.toFixed(1)));
  }
  for (let s = 0; s <= dur; s += 5) trace.append(el("text", { x: X(s * D.fps > n - 1 ? n - 1 : s * D.fps), y: T.h - 14, "text-anchor": "middle" }, s + " s"));
  trace.append(el("text", { x: T.l, y: T.h - 1 }, "video time"));
  trace.append(el("text", { x: T.l + 4, y: T.t + 10 }, "steering (+1 / -1 = 90° of wheel)"));
  const path = arr => arr.map((v, i) => (i ? "L" : "M") + X(i).toFixed(1) + " " + Y(v).toFixed(1)).join("");
  for (const name of NAMES) if (visible.has(name))
    trace.append(el("path", { d: path(D.series[name]), fill: "none", stroke: css(name), "stroke-width": 1.6, "stroke-linejoin": "round" }));
  trace.append(el("path", { d: path(D.series.truth), fill: "none", stroke: "var(--truth)", "stroke-width": 2.2, "stroke-linejoin": "round" }));
  trace.append(el("line", { id: "cur", x1: X(cursorIdx), x2: X(cursorIdx), y1: T.t, y2: T.h - T.b, stroke: "var(--accent)", "stroke-width": 1.5, "stroke-dasharray": "4 3" }));
}
function setCursor(i) { cursorIdx = Math.max(0, Math.min(n - 1, i)); const c = document.getElementById("cur"); if (c) { c.setAttribute("x1", X(cursorIdx)); c.setAttribute("x2", X(cursorIdx)); } }
const toggles = document.getElementById("toggles");
const legendTruth = document.createElement("button"); legendTruth.disabled = true; legendTruth.setAttribute("aria-pressed", "true");
legendTruth.innerHTML = '<span class="sw" style="background:var(--truth);height:4px"></span>human driver';
toggles.append(legendTruth);
for (const name of NAMES) {
  const b = document.createElement("button"); b.id = "tg-" + name; b.type = "button";
  b.setAttribute("aria-pressed", visible.has(name));
  b.innerHTML = `<span class="sw" style="background:${css(name)}"></span>${name}`;
  b.addEventListener("click", () => { visible.has(name) ? visible.delete(name) : visible.add(name); b.setAttribute("aria-pressed", visible.has(name)); drawTrace(); });
  toggles.append(b);
}
trace.addEventListener("pointermove", ev => {
  const r = trace.getBoundingClientRect(), x = (ev.clientX - r.left) / r.width * T.w;
  const i = Math.round((x - T.l) / (T.w - T.l - T.r) * (n - 1));
  if (i < 0 || i > n - 1) { tip.hidden = true; return; }
  const rowsHtml = [["human driver", "truth"], ...NAMES.filter(k => visible.has(k)).map(k => [k, k])]
    .map(([lab, k]) => `<div><span class="sw" style="background:${css(k)};vertical-align:middle;margin-right:.4rem"></span>${lab} ${D.series[k][i] >= 0 ? "+" : ""}${D.series[k][i].toFixed(3)}</div>`).join("");
  tip.innerHTML = `<div>${(i / D.fps).toFixed(1)} s</div>` + rowsHtml; tip.hidden = false;
  const px = (X(i) / T.w) * r.width;
  tip.style.left = Math.min(px + 14, r.width - tip.offsetWidth - 4) + "px"; tip.style.top = "12px";
});
trace.addEventListener("pointerleave", () => { tip.hidden = true; });
const vid = document.getElementById("vid");
vid.addEventListener("timeupdate", () => setCursor(Math.round(vid.currentTime * D.fps)));
trace.addEventListener("click", ev => { const r = trace.getBoundingClientRect(); const i = Math.round(((ev.clientX - r.left) / r.width * T.w - T.l) / (T.w - T.l - T.r) * (n - 1)); setCursor(i); try { vid.currentTime = cursorIdx / D.fps; } catch (e) {} });
drawTrace();

// ---- small-multiple bars (one measure each, fixed model order, best one emphasised)
const multi = document.getElementById("multi");
const MEAS = [["mae", "Test MAE", "all 9,000 frames"], ["curve", "Curve MAE", "frames with |steering| > 0.1"], ["jitter", "Jitter", "mean frame-to-frame change"]];
for (const [key, title, sub] of MEAS) {
  const box = document.createElement("div"); box.className = "panel";
  box.innerHTML = `<h3>${title}</h3><div class="sub">${sub}</div>`;
  const W = 320, rowH = 24, L = 124, Rr = 52, H = rowH * NAMES.length + 8;
  const s = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${title} by model` });
  const max = Math.max(...D.stats.map(d => d[key])), min = Math.min(...D.stats.map(d => d[key]));
  const bw = v => (v / max) * (W - L - Rr);
  D.stats.forEach((d, i) => {
    const y = 4 + i * rowH, best = d[key] === min;
    s.append(el("text", { x: L - 8, y: y + 14, "text-anchor": "end", class: "lab" }, d.name));
    s.append(el("rect", { x: L, y: y + 3, width: bw(d[key]), height: rowH - 8, rx: 3, fill: best ? "var(--accent)" : "var(--accent-soft)" }));
    s.append(el("text", { x: L + bw(d[key]) + 6, y: y + 14, class: "val", "font-weight": best ? 600 : 400 }, d[key].toFixed(4)));
  });
  if (key === "jitter") s.append(el("line", { x1: L + bw(D.truthJitter), x2: L + bw(D.truthJitter), y1: 2, y2: H - 2, stroke: "var(--fg)", "stroke-width": 1.2, "stroke-dasharray": "3 3" }));
  box.append(s); multi.append(box);
}

// ---- table
const bestMae = Math.min(...D.stats.map(d => d.mae));
document.getElementById("tbl").innerHTML = "<thead><tr><th>Model</th><th class='num'>Parameters</th><th class='num'>Val MAE</th><th class='num'>Test MAE</th><th class='num'>Curve MAE</th><th class='num'>Jitter</th><th class='num'>Best epoch</th></tr></thead><tbody>" +
  D.stats.map(d => `<tr class="${d.mae === bestMae ? "best" : ""}"><td>${d.name}</td><td class="num">${d.params.toLocaleString("en-US")}</td><td class="num">${d.val.toFixed(4)}</td><td class="num">${d.mae.toFixed(4)}</td><td class="num">${d.curve.toFixed(4)}</td><td class="num">${d.jitter.toFixed(4)}</td><td class="num">${d.best} / 15</td></tr>`).join("") + "</tbody>";
</script>
'''
(R / "experiment_results.html").write_text(page.replace("__DATA__", json.dumps(data)), encoding="utf-8")
print("written", (R / "experiment_results.html").stat().st_size)
