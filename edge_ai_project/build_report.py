"""Generate team_02_course_project_report.pdf (~8 pages) from verified repository evidence."""
import csv
import json
import os
import fitz

PROJ = os.path.dirname(os.path.abspath(__file__))
DATA = json.load(open(os.path.join(PROJ, "analysis_summary.json")))
FCFG = json.load(open(os.path.join(PROJ, "FINAL_CONFIG.json")))
BCHECK = json.load(open(os.path.join(PROJ, "board_check.json")))
HUB_TEST = json.load(open(os.path.join(PROJ, "hub_integration_test.json")))
COST_ROWS = list(csv.DictReader(open(os.path.join(PROJ, "cost_breakdown.csv"), encoding="utf-8")))

# Paths for embedded images
def img_uri(name):
    return name

# Build bench table rows
bench_rows_html = ""
for b in BCHECK["bench"]:
    hl = ' class="hl"' if (b["place"] == "sram" and b["kernel"] == "simd") else ""
    bench_rows_html += (
        f"<tr{hl}><td>{b['model'].title()}</td><td>{b['place']}</td><td>{b['kernel']}</td>"
        f"<td class='num'>{b['warm']['avg_us']:,.2f}</td>"
        f"<td class='num'>{b['warm']['min_us']}–{b['warm']['max_us']}</td>"
        f"<td class='num'>{b['cold']['avg_us']:,.2f}</td>"
        f"<td class='num'>{b['cold']['min_us']}–{b['cold']['max_us']}</td></tr>"
    )

# Build cost table rows
cost_rows_html = ""
for r in COST_ROWS:
    hl = ' class="hl"' if r["stage"] == "Total busy" else ""
    mem = f"{int(r['memory_bytes']):,}" if r["memory_bytes"] else "—"
    tpr = f"{float(r['time_per_run_us']):,.1f}" if r["time_per_run_us"] else "—"
    rps = f"{float(r['runs_per_s']):,.2f}" if r["runs_per_s"] else "—"
    cpu = f"{float(r['cpu_share_pct']):.2f}%" if r["cpu_share_pct"] else "—"
    ej = f"{float(r['incremental_energy_j']):.4f}" if r["incremental_energy_j"] else "—"
    cost_rows_html += (
        f"<tr{hl}><td><b>{r['stage']}</b></td><td>{r['where']}</td>"
        f"<td class='num'>{mem}</td><td>{r['memory_location']}</td>"
        f"<td class='num'>{tpr}</td><td class='num'>{rps}</td>"
        f"<td class='num'>{cpu}</td><td class='num'>{ej}</td></tr>"
    )

# Build 4-run table
r0, r1, r2, r3 = DATA["runs"]
def pa(r, k):
    d = r["per_action"].get(k)
    if not d: return "—"
    return f"{d['correct']}/{d['true']} ({d['false']}F)"

eval_rows = [
    ("Valid / CRC / Missing", f"Yes / 0 / 0", f"Yes / 0 / 0", f"Yes / 0 / 0", f"Yes / 0 / 0"),
    ("circle_need", "0", "3", "0", "3"),
    ("Word R / P (delay)", f"{r0['word_r']:.2f} ({r0['word_ok']}/{r0['word_true']}) / {r0['word_p']:.2f} ({r0['word_dly']} s)",
     f"{r1['word_r']:.2f} ({r1['word_ok']}/{r1['word_true']}) / {r1['word_p']:.2f} ({r1['word_dly']} s)",
     f"{r2['word_r']:.2f} ({r2['word_ok']}/{r2['word_true']}) / {r2['word_p']:.2f} ({r2['word_dly']} s)",
     f"{r3['word_r']:.2f} ({r3['word_ok']}/{r3['word_true']}) / {r3['word_p']:.2f} ({r3['word_dly']} s)"),
    ("Gesture R / P (delay)", f"{r0['gest_r']:.2f} ({r0['gest_ok']}/{r0['gest_true']}) / {r0['gest_p']:.2f} ({r0['gest_dly']} s)",
     f"{r1['gest_r']:.2f} ({r1['gest_ok']}/{r1['gest_true']}) / {r1['gest_p']:.2f} ({r1['gest_dly']} s)",
     f"{r2['gest_r']:.2f} ({r2['gest_ok']}/{r2['gest_true']}) / {r2['gest_p']:.2f} ({r2['gest_dly']} s)",
     f"{r3['gest_r']:.2f} ({r3['gest_ok']}/{r3['gest_true']}) / {r3['gest_p']:.2f} ({r3['gest_dly']} s)"),
    ("Action Recall", f"{r0['act_r']:.2f} ({r0['act_ok']}/{r0['act_true']})", f"<b>{r1['act_r']:.2f} ({r1['act_ok']}/{r1['act_true']})</b>",
     f"{r2['act_r']:.2f} ({r2['act_ok']}/{r2['act_true']})", f"<b>{r3['act_r']:.2f} ({r3['act_ok']}/{r3['act_true']})</b>"),
    ("Action Precision", f"{r0['act_p']:.2f}", f"<b>{r1['act_p']:.2f}</b>", f"{r2['act_p']:.2f}", f"<b>{r3['act_p']:.2f}</b>"),
    ("Action F1", f"{r0['act_f1']:.3f}", f"<b>{r1['act_f1']:.3f} (+0.070)</b>", f"{r2['act_f1']:.3f}", f"<b>{r3['act_f1']:.3f} (+0.064)</b>"),
    ("Avg Action Delay", f"{r0['act_dly']} s", f"{r1['act_dly']} s", f"{r2['act_dly']} s", f"{r3['act_dly']} s"),
    ("False Wake-ups / hr", f"{r0['fw_h']:.1f}", f"{r1['fw_h']:.1f}", f"{r2['fw_h']:.1f}", f"{r3['fw_h']:.1f}"),
    ("Urgent (correct/true)", pa(r0, "urgent"), f"<b>{pa(r1, 'urgent')}</b>", pa(r2, "urgent"), f"<b>{pa(r3, 'urgent')}</b>"),
    ("Visitor (correct/true)", pa(r0, "visitor"), f"<b>{pa(r1, 'visitor')}</b>", pa(r2, "visitor"), f"<b>{pa(r3, 'visitor')}</b>"),
    ("Message / Ring / Cancel", f"{pa(r0,'message')} | {pa(r0,'ring')} | {pa(r0,'cancel')}",
     f"{pa(r1,'message')} | {pa(r1,'ring')} | {pa(r1,'cancel')}",
     f"{pa(r2,'message')} | {pa(r2,'ring')} | {pa(r2,'cancel')}",
     f"{pa(r3,'message')} | {pa(r3,'ring')} | {pa(r3,'cancel')}"),
    ("DND (tilt toggle)", "—", "—", pa(r2, "dnd"), f"<b>{pa(r3, 'dnd')}</b>"),
    ("Board Busy (%)", f"{r0['busy_pct']:.2f}%", f"{r1['busy_pct']:.2f}%", f"{r2['busy_pct']:.2f}%", f"{r3['busy_pct']:.2f}%"),
]
eval_rows_html = "".join(f"<tr><td><b>{a}</b></td><td>{b}</td><td>{c}</td><td>{d}</td><td>{e}</td></tr>" for a,b,c,d,e in eval_rows)

mem = DATA["memory"]
en = DATA["energy"]
usb = DATA["usb"]

CSS = """
@page { size: A4; margin: 10mm 11mm 10mm 11mm; }
body { font-family: Helvetica, Arial, sans-serif; font-size: 7.7pt; line-height: 1.28; color: #1f2937; }
h1 { font-size: 16pt; color: #163a6b; margin: 0 0 2pt 0; }
h2 { font-size: 10.8pt; color: #163a6b; border-bottom: 1.2pt solid #163a6b; padding-bottom: 1.5pt; margin: 4pt 0 3.5pt 0; }
h3 { font-size: 8.6pt; color: #1f5c3a; margin: 5pt 0 2pt 0; }
p { margin: 0 0 3.2pt 0; text-align: left; }
ul, ol { margin: 1.5pt 0 3.5pt 13pt; padding: 0; }
li { margin-bottom: 1.5pt; }
table { width: 100%; border-collapse: collapse; margin: 3pt 0 4.5pt 0; font-size: 6.7pt; }
th { background-color: #e8eef7; color: #163a6b; font-weight: bold; text-align: left; padding: 2.2pt 3pt; border: 0.35pt solid #b8c7dc; border-bottom: 1.2pt solid #163a6b; }
td { padding: 1.6pt 3pt; border: 0.35pt solid #cbd5e1; vertical-align: top; }
tr:nth-child(even) td { background: #f8fafc; }
tr.hl td { background: #e6f4ea; font-weight: bold; }
.num { text-align: right; white-space: nowrap; }
.box { background: #f1f5f9; border-left: 2.5pt solid #163a6b; padding: 3.5pt 6pt; margin: 3pt 0 4pt 0; font-size: 7.2pt; }
.green { background: #ecfdf5; border-left: 2.5pt solid #1f7a4c; padding: 3.5pt 6pt; margin: 3pt 0 4pt 0; font-size: 7.3pt; }
.amber { background: #fffbeb; border-left: 2.5pt solid #b45309; padding: 3.5pt 6pt; margin: 3pt 0 4pt 0; font-size: 7.2pt; }
.kpi-table td { background: #f8fafc; border: 0.5pt solid #cbd5e1; text-align: center; padding: 3.5pt 3pt; }
.kpi-val { font-size: 10.5pt; font-weight: bold; color: #163a6b; display: block; }
.kpi-lbl { font-size: 6.4pt; color: #475569; }
.small { font-size: 6.6pt; color: #475569; }
.mono { font-family: Courier, monospace; font-size: 6.6pt; }
.pb { page-break-before: always; }
.sub { font-size: 8.6pt; color: #475569; margin: 0 0 5pt 0; }
.figcap { font-size: 6.5pt; color: #475569; font-style: italic; margin: 1pt 0 3.5pt 0; text-align: center; }
img { width: 96%; height: auto; display: block; margin: 2pt auto 1pt auto; }
code { font-family: Courier, monospace; font-size: 6.7pt; background: #eef2f6; padding: 0.3pt 1.5pt; }
"""

HTML = f"""<!DOCTYPE html><html><head><style>{CSS}</style></head><body>

<!-- ============================ PAGE 1 ============================ -->
<p class="small">AI255TBD Edge AI &middot; Course Project Final Report &middot; 19 December 2026</p>
<h1>The Complete Smart Doorbell</h1>
<p class="sub">Team 02 &mdash; <b>Edge experts</b> &middot; ESP32-S3-DevKitC-1 N16R8 (240 MHz, ESP-NN, Native USB COM10)</p>

<table>
  <tr><th>Team Member</th><th>Primary Focus (subject to team confirmation)</th></tr>
  <tr><td>Ajay Balaji Srinivas</td><td>Assignment 2 ears / MFCC extraction &amp; word model pipeline</td></tr>
  <tr><td>Anika U Bhat</td><td>Gesture model, continuous-stream detection logic &amp; <code>circle_need=3</code> improvement</td></tr>
  <tr><td>Atul Roshan Naik</td><td>ESP32-S3 deployment, SRAM+SIMD benchmarking, USB serial fix &amp; cost breakdown</td></tr>
  <tr><td>Sahasra Vankadara</td><td>Assignment 1 battery server integration, hub replies/DND, evaluation &amp; responsible AI</td></tr>
</table>

<div class="green">
<b>Executive Summary.</b> We integrated all four semester assignments into a single offline smart doorbell running simultaneously on one ESP32-S3 N16R8 board. Both our word and gesture classifiers use our own Assignment 3/4 <b>PTQ8</b> quantiser, placed together in internal <b>SRAM</b> with Espressif <b>ESP-NN SIMD</b> kernels. After fixing a host-side <code>pyserial</code> timeout race that caused native USB CRC corruption, we tuned only on Day 1 and froze a single targeted improvement &mdash; class-specific confirmation requiring three consecutive qualifying <code>circle</code> predictions (<code>circle_need=3</code>). On held-out unseen Day 2 hardware streaming, Action F1 rose from <b>0.857 to 0.921</b> (+0.064), urgent alerts reached <b>3/3</b>, visitor wake-ups reached <b>22/22</b>, board busy time stayed at <b>25.46%</b> (est. <b>57.28 J/day</b> datasheet reference), and every decision received a live Assignment 1 battery estimate and grounded template reply via our local hub in <b>18.8 ms</b> average.
</div>

<table class="kpi-table">
  <tr>
    <td><span class="kpi-val">0.896 / 0.921</span><span class="kpi-lbl">Action F1 (Day 1 / Day 2 Final)</span></td>
    <td><span class="kpi-val">1/2 &amp; 3/3</span><span class="kpi-lbl">Urgent Recall (Day 1 / Day 2)</span></td>
    <td><span class="kpi-val">25.46%</span><span class="kpi-lbl">Board Busy Time (300 s)</span></td>
    <td><span class="kpi-val">57.28 J</span><span class="kpi-lbl">Est. Daily Energy (Datasheet)</span></td>
    <td><span class="kpi-val">0 / 0</span><span class="kpi-lbl">CRC Errors / Missing Frames</span></td>
  </tr>
</table>

<h2>1. System Objective and Integrated Architecture</h2>
<p>Our goal is an end-to-end, fully offline doorbell where raw sound and motion are processed directly on the ESP32-S3 and <b>only compact detections and decisions leave the device</b>. No Wi-Fi, cloud API, or external microphone/IMU hardware is attached; the laptop replays Team 02's 300-second compressed day at real-time speed (20 ms ticks: 320 audio samples at 16 kHz + 1 six-axis IMU sample at 50 Hz) over native USB CDC (<code>COM10</code>).</p>

<img src="{img_uri('fig_system_arch.png')}"/>
<p class="figcap">Figure 1. Integrated Team 02 smart doorbell architecture across laptop front door, ESP32-S3 board, and local hub with Assignment 1 battery service.</p>

<ul>
  <li><b>Assignment 1 &mdash; Battery Brain (<code>edge_ai_assignment1</code>):</b> Unmodified PyTorch <code>BatteryNet</code> (1,281 params, val MAE 3.98 days) served via FastAPI on <code>127.0.0.1:8001</code>. The hub calls <code>POST /predict</code> on every decision with today's cumulative visitor count as <code>rings_per_day</code>.</li>
  <li><b>Assignment 2 &mdash; Ears (<code>features.h</code>):</b> On-board radix-2 FFT + HTK mel filterbank (40 mels) + DCT-II producing 13 MFCCs every 20 ms hop (30 ms Hann window, <code>nfft=512</code>).</li>
  <li><b>Assignment 3 &mdash; Understanding (<code>word_model.h</code>, <code>mlp.h</code>):</b> Our own PTQ8 integer quantiser (<code>quantise_tensor</code>, <code>calibrate</code>, <code>quantise</code>, <code>int_forward</code>, <code>fake_quant</code>) applied to a 1 s MFCC window (49&times;13 = 637 inputs) predicting <code>on, off, stop, go, _unknown, _silence</code>.</li>
  <li><b>Assignment 4 &mdash; Gestures &amp; Hardware Sense (<code>gesture_model.h</code>):</b> Same PTQ8 quantiser applied to a 2 s IMU window (100&times;6 = 600 inputs) predicting <code>idle, wave, circle, shake, knock, tilt</code>, with systematic placement/kernel benchmarking to select SRAM + ESP-NN SIMD.</li>
  <li><b>New Project Logic (<code>door_logic.h</code>, <code>hub/</code>):</b> Continuous sliding-window confirmation, door state machine (6 s awake window after <code>wave</code>/<code>knock</code>, one command then sleep, <code>tilt</code> toggles DND), and deterministic owner replies.</li>
</ul>

<h3>Door Rules Preserved</h3>
<p>A <code>wave</code> or <code>knock</code> wakes the doorbell (<code>visitor</code>) and opens a 6 s awake window. Within that window, <code>go</code> triggers <code>ring</code>; <code>on</code> or <code>circle</code> triggers <code>message</code>; <code>stop</code> or <code>off</code> triggers <code>cancel</code>; and <code>shake</code> triggers <code>urgent</code>. A <code>tilt</code> toggles Do Not Disturb (<code>dnd</code>): while ON, <code>ring</code> and <code>message</code> are logged and held (<code>notified=False</code>), whereas <code>urgent</code> always notifies. Words heard while asleep are ignored.</p>

<!-- ============================ PAGE 2 ============================ -->
<div class="pb"></div>
<h2>2. Dataset, Preprocessing, Model Training &amp; Quantisation</h2>
<p>Both models were trained deterministically inside <code>project_models.ipynb</code> (<code>TEAM = 2</code>) using the Assignment 3/4 virtual environment (Python 3.11.9, NumPy 2.4.6, PyTorch 2.15.0+cpu, Matplotlib 3.11.2). Header export (<code>export_model.py</code>) used system Python 3.14.0 because line 95 of the supplied exporter contains Python 3.12+ nested double-quoted f-string syntax.</p>

<h3>Quantiser Reuse &amp; Self-Tests</h3>
<p>We copied our five completed functions verbatim from <code>edge_ai_assignment3_4/doorbell_gesture.ipynb</code> into cell 3 of <code>project_models.ipynb</code>, preserving exact rounding (<code>np.floor(x / scale + 0.5)</code>) and straight-through estimator gradients in <code>fake_quant</code>. The supplied cell 4 test suite verified all five functions before training:</p>
<div class="box"><code>all five functions work the way the board expects (8-bit agreement with float: 98%)</code></div>

<h3>Model Choice, Held-Out Accuracies &amp; Frozen Hashes</h3>
<p>We selected <b>PTQ8</b> for both models because it matches full float accuracy on our Team 02 datasets, requires no QAT fine-tuning complexity, unlocks Espressif's ESP-NN 8-bit SIMD kernel on the ESP32-S3, and fits both models simultaneously inside internal SRAM (84.5 KB combined vs 237.6 KB largest free block). Note that a 2-bit model is still stored one weight per byte by this runtime (no packed 2-bit kernel), so PTQ8 yields better accuracy at identical runtime footprint and speed.</p>

<table>
  <tr><th>Model</th><th>Architecture</th><th>Dataset (Train / Test)</th><th>Classes</th><th class="num">Float Acc</th><th class="num">PTQ8 Acc</th><th class="num">Params</th><th class="num">.npz / .h Bytes</th></tr>
  <tr>
    <td><b>Word</b><br/><span class="small">model_word.npz</span></td>
    <td>637 &rarr; 64 &rarr; 32 &rarr; 6</td>
    <td>720 (144&times;5) / 72 clips<br/><span class="small">49&times;13 MFCC</span></td>
    <td class="small">on, off, stop, go, _unknown, _silence</td>
    <td class="num">0.931</td><td class="num"><b>0.931</b></td><td class="num">43,110</td><td class="num">47,744 / 187,073</td>
  </tr>
  <tr>
    <td><b>Gesture</b><br/><span class="small">model_gesture.npz</span></td>
    <td>600 &rarr; 64 &rarr; 32 &rarr; 6</td>
    <td>600 / 120 windows<br/><span class="small">100&times;6 IMU</span></td>
    <td class="small">idle, wave, circle, shake, knock, tilt</td>
    <td class="num">0.908</td><td class="num"><b>0.917</b></td><td class="num">40,742</td><td class="num">45,320 / 174,494</td>
  </tr>
</table>

<p class="small"><b>Frozen artifact SHA-256 prefixes (recorded in <code>FINAL_CONFIG.json</code>):</b>
<code>model_word.npz</code>: <code>{FCFG['models']['word']['sha256'][:16]}...</code> &middot;
<code>word_model.h</code>: <code>{FCFG['models']['word']['header_sha256'][:16]}...</code> &middot;
<code>model_gesture.npz</code>: <code>{FCFG['models']['gesture']['sha256'][:16]}...</code> &middot;
<code>gesture_model.h</code>: <code>{FCFG['models']['gesture']['header_sha256'][:16]}...</code></p>

<h3>Pre-Deployment Transport Debugging: Native USB (<code>COM10</code>) CRC Corruption</h3>
<p>Before running our trained models, the starter firmware with demo models suffered repeatable streaming failures on native USB CDC (<code>COM10</code>): 21 bad CRCs / 20 missing frames in 60 s (<code>run_02_demo.json</code>), 20 / 20 in a retry (<code>run_02_demo_retry.json</code>), and 6 / 6 in a 15 s check (<code>run_02_transport_check.json</code>). Crucially, <b>every single byte arrived</b> (<code>bytes_in = bytes_sent + 13</code> for the end frame), and every tiny 25 B motion frame passed CRC while larger 653 B audio frames failed at non-deterministic offsets.</p>

<p>Increasing <code>Serial.setRxBufferSize()</code> from 4,096 to 32,768 and splitting audio/motion writes did not help. Comparing against our clean Assignment 2 code revealed that <code>edge_ai_project/board_link.py</code> mutated <code>self.s.timeout</code> twice on every 0.1 s poll in the background reader thread while the main thread called <code>b.s.write()</code>. Controlled 10 s hardware isolation probes on <code>COM10</code> proved this definitively:</p>

<table>
  <tr><th>Isolation Test (10 s, 500 ticks, COM10)</th><th class="num">Frames OK</th><th class="num">Bad CRC</th><th class="num">Missing</th><th>Conclusion</th></tr>
  <tr><td>Back-to-back writes, no reader thread</td><td class="num">1,001</td><td class="num"><b>0</b></td><td class="num"><b>0</b></td><td>Firmware parser &amp; CRC are clean</td></tr>
  <tr><td>Original <code>read_frame()</code> thread (mutates timeout)</td><td class="num">993</td><td class="num">8</td><td class="num">7</td><td>Reproduces original failure rate</td></tr>
  <tr><td>Toggling <code>b.s.timeout</code> every 5 ms (no reads)</td><td class="num">936</td><td class="num"><b>65</b></td><td class="num"><b>65</b></td><td>Smoking gun: port reconfiguration race</td></tr>
  <tr><td>Polling <code>in_waiting</code> only / no timeout mutation</td><td class="num">1,001</td><td class="num"><b>0</b></td><td class="num"><b>0</b></td><td>Safe on Windows <code>usbser.sys</code></td></tr>
</table>

<p><b>Fix:</b> Removed all <code>self.s.timeout</code> mutation from <code>Board.read_frame()</code> (now polls <code>in_waiting</code>, reads available bytes, or sleeps 5 ms). No CRC or validity checks were weakened, and no firmware change was needed. Verification runs passed with <b>0 bad CRCs, 0 missing frames</b> over 15 s (<code>run_02_fix_verify_15s.json</code>) and 60 s (<code>run_02_fix_verify_60s.json</code>). We also raised the laptop reader's idle timeout in <code>play_scene.py</code> from 30 s to 60 s after Day 1's legitimate 29.74 s quiet gap (135.89–165.63 s) tripped the 30 s timeout.</p>

<!-- ============================ PAGE 3 ============================ -->
<div class="pb"></div>
<h2>3. Hardware Deployment &amp; Placement/Kernel Benchmarking</h2>
<p>Both exported PTQ8 headers were compiled into <code>doorbell_system/doorbell_system.ino</code> (ESP32 Arduino core 3.x, <code>ESP32S3 Dev Module</code>, 240 MHz, <code>USB CDC On Boot: Enabled</code>, <code>OPI PSRAM</code>, <code>espnn=yes</code>). Using <code>board_check.py</code> (<code>board_check.json</code>), we timed all 18 placement &times; kernel combinations with both warm and cold (256 KB PSRAM eviction buffer) cache states.</p>

<img src="{img_uri('fig_placement_bench.png')}"/>
<p class="figcap">Figure 2. Warm and cold inference latency across Flash, PSRAM, and internal SRAM with C, ESP-NN ANSI, and ESP-NN SIMD kernels (<code>board_check.json</code>).</p>

<table>
  <tr><th>Model</th><th>Place</th><th>Kernel</th><th class="num">Warm Avg (&micro;s)</th><th class="num">Warm Min–Max</th><th class="num">Cold Avg (&micro;s)</th><th class="num">Cold Min–Max</th></tr>
  {bench_rows_html}
</table>

<h3>Why We Selected Simultaneous SRAM + SIMD</h3>
<ul>
  <li><b>Speedup:</b> Word inference drops from <code>4,312.75 &micro;s</code> (Flash + C) to <b><code>683.70 &micro;s</code></b> (SRAM + SIMD) &mdash; a <b>6.3&times; speedup</b>. Gesture drops from <code>4,059.64 &micro;s</code> to <b><code>616.73 &micro;s</code></b> &mdash; a <b>6.6&times; speedup</b>.</li>
  <li><b>Cache stability:</b> Cold penalties are under 9 &micro;s in SRAM (vs 17.5 &micro;s on Flash SIMD and 10.0 &micro;s on PSRAM SIMD), keeping jitter negligible during real-time streaming.</li>
  <li><b>Memory headroom:</b> Pre-placement heap had <code>294,680 B</code> free internal SRAM (<code>237,556 B</code> largest contiguous block). Both models together consume <code>43,416 + 41,048 = 84,464 B</code> of weights/biases (<code>84,656 B</code> with 16-byte alignment padding), leaving <b><code>209,712 B</code> free SRAM</b> (<code>151,540 B</code> largest block) and <code>8,115,756 B</code> free PSRAM after simultaneous placement.</li>
  <li><b>CLI enforcement:</b> We extended <code>play_scene.py</code> with <code>--word-place</code>, <code>--gesture-place</code>, <code>--word-kernel</code>, and <code>--gesture-kernel</code>, verifying every <code>OK</code> reply and checking <code>INFO</code> before starting <code>STREAM</code> so every run JSON records the exact simultaneous hardware state.</li>
</ul>

<div class="box"><b>Demo-model domain shift lesson:</b> Before uploading our own models, 60 s of streaming on the instructor's demo models (trained at a different door) triggered 57 false <code>stop</code> detections because our door's synthetic hum and noise differ. Uploading Team 02's own PTQ8 models immediately eliminated those false triggers (word precision jumped to 0.88 on Day 1).</div>

<!-- ============================ PAGE 4 ============================ -->
<div class="pb"></div>
<h2>4. Detection Logic, Tuning &amp; Deliberate Improvement</h2>
<p>With both PTQ8 models deployed in SRAM + SIMD and default settings (<code>word_hop=10, word_thr=0.80, word_need=2, word_cool=1.0, gest_hop=10, gest_thr=0.80, gest_need=2, gest_cool=2.0, awake=6.0</code>), our valid 300 s Day 1 hardware baseline (<code>run_02_baseline_020109.json</code>) scored <b>0.74 Action recall / 0.93 precision (F1 = 0.826)</b>, missing 9 of 35 actions &mdash; including <b>both urgent alerts (0/2)</b> and 4 visitor wake-ups (15/19).</p>

<h3>Root Pattern in Raw Sliding-Window Traces</h3>
<p>Inspecting cached gesture probabilities from <code>scene_02.npz</code> revealed that most missed detections were caused by <b>short 0.2 s leading-edge transients</b> misclassified as <code>circle</code> (or <code>knock</code>). At <code>gest_hop=10</code> (0.2 s/step) and <code>gest_need=2</code>, two consecutive transient frames fire immediately, entering the 2.0 s cooldown or consuming the awake window before the true gesture fills the window:</p>
<ul>
  <li><b>40.26 s (<code>wave</code>):</b> Leading edge emits <code>circle 0.88, 0.82</code>, suppressing <code>wave 0.99–1.00</code> for 1.2 s (losing <code>visitor</code> and follow-up <code>message</code>).</li>
  <li><b>125.93 s (<code>shake</code>):</b> Leading edge emits <code>circle 1.00, 0.94</code>, firing a false <code>message</code> before <code>shake 1.00</code> arrives (losing <code>urgent</code>).</li>
  <li><b>226.40 s (<code>knock</code>):</b> Leading edge emits <code>circle 0.93, 0.96</code>, suppressing <code>knock 0.98, 0.99, 0.95</code> (losing <code>visitor</code>).</li>
</ul>

<img src="{img_uri('day1_tuning.png')}"/>
<p class="figcap">Figure 3. Day 1 one-at-a-time gesture parameter sweep using cached PTQ8 predictions (14,901 gesture runs, 1,496 word runs). Labels show false wake-ups/hr.</p>

<h3>Class-Specific Confirmation Experiment (Day 1 Only, 5-Phase Robustness)</h3>
<p>In the one-at-a-time sweep, <code>gest_hop=15</code> peaked at F1 = 0.909 at offset 0, but a 5-phase grid-offset check exposed severe phase sensitivity (F1 range <code>0.759–0.909</code>, mean <code>0.820</code>, mean false wake-ups <code>14.4/h</code>). By contrast, raising confirmation to 3 consecutive runs <b>specifically for <code>circle</code></b> (<code>circle_need=3</code>) targets the leading-edge artifact without hurting fragile <code>knock</code> wake-ups:</p>

<table>
  <tr><th>Candidate (Day 1 Only)</th><th class="num">Off=0 F1</th><th class="num">Off=0 Urg</th><th class="num">Off=0 Vis</th><th class="num">Off=0 fw/h</th><th class="num">5-Phase F1 Mean (Min–Max)</th><th class="num">Urg Mean</th><th class="num">Vis Mean</th><th class="num">fw/h Mean</th><th class="num">Delay Mean</th></tr>
  <tr><td>Baseline (<code>circle_need=0</code>)</td><td class="num">0.826</td><td class="num">0/2</td><td class="num">15/19</td><td class="num">12.0</td><td class="num">0.816 (0.767–0.871)</td><td class="num">0.40/2</td><td class="num">14.4/19</td><td class="num">12.0</td><td class="num">0.648 s</td></tr>
  <tr><td><code>gest_thr=0.85</code></td><td class="num">0.875</td><td class="num">0/2</td><td class="num">16/19</td><td class="num">0.0</td><td class="num">0.829 (0.767–0.875)</td><td class="num">0.40/2</td><td class="num">14.6/19</td><td class="num">7.2</td><td class="num">0.666 s</td></tr>
  <tr class="hl"><td><code>circle_need=3</code> (Frozen)</td><td class="num">0.896</td><td class="num">1/2</td><td class="num">17/19</td><td class="num">24.0</td><td class="num">0.886 (0.844–0.926)</td><td class="num">1.00/2</td><td class="num">16.2/19</td><td class="num">14.4</td><td class="num">0.640 s</td></tr>
  <tr><td><code>knock_need=3</code></td><td class="num">0.714</td><td class="num">0/2</td><td class="num">12/19</td><td class="num">0.0</td><td class="num">0.748 (0.701–0.793)</td><td class="num">0.40/2</td><td class="num">12.4/19</td><td class="num">2.4</td><td class="num">0.650 s</td></tr>
  <tr><td><code>circle+knock_need=3</code></td><td class="num">0.814</td><td class="num">1/2</td><td class="num">14/19</td><td class="num">0.0</td><td class="num">0.826 (0.779–0.889)</td><td class="num">1.00/2</td><td class="num">14.2/19</td><td class="num">2.4</td><td class="num">0.638 s</td></tr>
  <tr><td>Uniform <code>gest_need=3</code></td><td class="num">0.814</td><td class="num">1/2</td><td class="num">14/19</td><td class="num">0.0</td><td class="num">0.833 (0.814–0.889)</td><td class="num">1.00/2</td><td class="num">14.4/19</td><td class="num">0.0</td><td class="num">0.777 s</td></tr>
</table>

<p><b>Implementation &amp; verification:</b> Added <code>int circle_need = 0;</code> to <code>door_logic.h</code>, exposed it in <code>SET</code>/<code>GET</code>/<code>INFO</code> in <code>doorbell_system.ino</code>, and mirrored it in <code>doorbell_twin.py</code>. All thresholds, cooldowns, door rules, non-circle gestures, and word classes remain untouched. Seven focused regression tests (<code>test_circle_need.py</code>) passed: <code>circle_need=0</code> matches baseline, <code>circle_need=3</code> blocks 2 and fires on the 3rd, resets on interruption, leaves <code>wave/shake/knock/tilt</code> and words unchanged, and preserves cooldown/DND rules. After freezing <code>FINAL_CONFIG.json</code> on Day 1, we never tuned on Day 2.</p>

<!-- ============================ PAGE 5 ============================ -->
<div class="pb"></div>
<h2>5. Day 1 and Held-Out Day 2 Evaluation</h2>
<p>All four 300-second hardware runs completed as <b>VALID</b> on <code>COM10</code> at <code>1.0&times;</code> real-time speed with both PTQ8 models in SRAM + SIMD, <code>0</code> bad CRCs, <code>0</code> missing frames, and exact sample counts (<code>4,800,000</code> audio, <code>15,000</code> motion). Every single hardware run matched its digital twin <b>bit-for-bit</b> on every metric.</p>

<img src="{img_uri('fig_day_comparison.png')}"/>
<p class="figcap">Figure 4. End-to-end hardware performance before and after enabling frozen <code>circle_need=3</code> on Day 1 (tuning scene) and Day 2 (unseen evaluation).</p>

<table>
  <tr><th>Metric (300 s Hardware Run)</th><th>Day 1 Baseline<br/><span class="small">run_02_baseline_020109</span></th><th>Day 1 Final<br/><span class="small">run_02_final</span></th><th>Day 2 Baseline<br/><span class="small">run_02_day2_baseline</span></th><th>Day 2 Final<br/><span class="small">run_02_day2_final</span></th></tr>
  {eval_rows_html}
</table>

<h3>Held-Out Classification vs Continuous-Stream Scores</h3>
<p>Our held-out single-clip/window accuracies (Word <b>93.1%</b>, Gesture <b>91.7%</b>) differ from continuous-stream scores (Gesture precision 0.66–0.91, Action recall 0.74–0.91) for three reasons: (1) sliding windows frequently capture <i>partial</i> gestures at onset/offset transitions where class ambiguity spikes; (2) the door state machine couples events sequentially, so a single missed wake-up cascades into losing the follow-up command word (note that with 35–45 actions per day, one action shifts recall by 2.2–2.9 percentage points); and (3) chatter and passer-by words lower standalone word precision even when safely ignored while asleep.</p>

<h3>Operating Point &amp; Generalization</h3>
<p>For a smart doorbell, missing a real visitor or urgent knock is costly, while an occasional extra wake-up (24/h = 2 per 5-minute compressed day) is tolerable. <code>circle_need=3</code> improved <b>Action F1 on both days</b> &mdash; Day 1: <code>0.826 &rarr; 0.896</code> (+0.070); unseen Day 2: <code>0.857 &rarr; 0.921</code> (+0.064) &mdash; with <b>zero false urgent alerts</b>, <b>3/3 urgent</b> and <b>22/22 visitor</b> on Day 2, and identical 25.46% board CPU load. The only trade-off was +12/h false wake-ups on Day 1 (unchanged at 24.0/h on Day 2) and +14–39 ms average action latency.</p>

<h3>Three Concrete Errors Explained (from Final Run Logs)</h3>
<ol>
  <li><b>Day 1 Final, 229.61 s (<code>shake</code> &rarr; <code>knock</code>, missed <code>urgent</code>):</b> The true <code>shake</code> gesture was misclassified as <code>knock</code> (conf 0.83) at 230.60 s, producing a false <code>visitor</code> instead of an <code>urgent</code> alert. Because <code>circle_need=3</code> overrides only <code>circle</code>, this <code>shake</code>&ndash;<code>knock</code> confusion remained.</li>
  <li><b>Day 1 Final, 260.45 s (missed <code>knock</code> &rarr; cascading <code>ring</code> loss):</b> A weak <code>knock</code> failed to fire, so the doorbell never woke up. The visitor's subsequent word <code>go</code> at 264.44 s was heard correctly (264.99 s, conf 0.91) but ignored because the door was asleep &mdash; demonstrating how a wake-up miss cascades to later actions.</li>
  <li><b>Day 2 Final, 45.08 s &amp; 73.81 s (<code>tilt</code> &rarr; <code>circle</code>, missed <code>dnd</code>):</b> Two owner <code>tilt</code> toggles emitted <code>circle</code> (conf 0.91 at 45.40 s; 1.00 at 74.00 s) instead of <code>tilt</code>, missing 2 of 4 DND toggles. (Notably, <code>circle_need=3</code> <i>rescued</i> the 167.48 s toggle, allowing DND to turn OFF at 168.20 s.)</li>
</ol>

<!-- ============================ PAGE 6 ============================ -->
<div class="pb"></div>
<h2>6. Cost Breakdown, Communication, Energy &amp; Battery Reasoning</h2>
<p>Table 6 consolidates all stage costs from the Day 2 final hardware run (<code>run_02_day2_final.json</code>, saved as <code>cost_breakdown.csv</code>). Source-derived memory sizes were audited directly from <code>features.h</code>, <code>mlp.h</code>, <code>doorbell_system.ino</code>, and both exported headers without double-counting shared buffers.</p>

<table>
  <tr><th>Stage</th><th>Where</th><th class="num">Memory (B)</th><th>Memory Location / Detail</th><th class="num">Time/Run (&micro;s)</th><th class="num">Runs/s</th><th class="num">CPU %</th><th class="num">Inc. E (J)</th></tr>
  {cost_rows_html}
</table>

<h3>Source-Derived Memory Accounting vs Measured Heap</h3>
<ul>
  <li><b>MFCC dynamic arrays (<code>features.h</code>):</b> Verified from <code>begin()</code> for <code>win=480, nfft=512, nb=257, mels=40, mfcc=13</code>: <code>window</code> (1,920) + <code>re</code> (2,048) + <code>im</code> (2,048) + <code>pw</code> (1,028) + <code>melw</code> (41,120) + <code>melv</code> (160) + <code>cosT</code> (1,024) + <code>sinT</code> (1,024) + <code>dct</code> (2,080) = <b><code>52,452 B</code></b> persistent heap (temporary 336 B <code>edge[]</code> freed inside <code>begin()</code>).</li>
  <li><b>Models &amp; shared activations (<code>mlp.h</code>):</b> Word weights+biases = <code>43,416 B</code> (<code>43,512 B</code> allocated with 16 B alignment); Gesture = <code>41,048 B</code> (<code>41,144 B</code> allocated). Both share one static <code>bufA[1024]+bufB[1024]</code> = <b><code>2,048 B</code></b> (counted once). Flash rodata copies remain alongside metadata (128 B word, 72 B gesture).</li>
  <li><b>Measured heap check:</b> <code>board_check.json</code> reported <code>294,680 B</code> free SRAM before placement; <code>run_02_day2_final.json</code> reported <code>209,712 B</code> free SRAM after placing both models simultaneously (<code>&Delta; = 84,968 B</code>, matching <code>84,656 B</code> requested + allocator headers).</li>
</ul>

<h3>USB Communication Breakdown</h3>
<p>In one 300 s day, <b><code>10,170,013 B</code></b> entered the board: <code>9,600,000 B</code> raw int16 audio (16 kHz &times; 2 B), <code>180,000 B</code> raw IMU (50 Hz &times; 12 B), and <code>390,013 B</code> framing/CRC overhead (30,001 frames &times; 13 B, including the 13 B end frame). Only <b><code>2,338 B</code></b> left the board (54 <code>V</code> frames &times; 27 B + 44 <code>C</code> frames &times; 20 B) &mdash; a <b>4,106&times; bandwidth reduction</b> vs transmitting raw audio. <i>Note:</i> In <code>doorbell_system.ino</code> line 187, <code>st.bytesOut</code> is formatted before <code>sendFrame(s, 'S', ...)</code>, so the reported <code>bytes_out</code> excludes the final summary frame.</p>

<img src="{img_uri('fig_cost_energy.png')}"/>
<p class="figcap">Figure 5. Day 2 final board CPU utilization (left) and incremental active energy above the WAITI idle floor (right).</p>

<h3>Datasheet Energy Estimate (Not a Direct Measurement)</h3>
<div class="box">
<b>Reference condition:</b> Espressif <i>ESP32-S3 Series Datasheet v2.2</i>, Table 5-9 (pp. 67&ndash;68), 240 MHz, peripheral clocks enabled, radios off, 3.3 V supply:<br/>
&bull; WAITI idle: <code>47.6 mA &times; 3.3 V = 0.15708 W</code> &nbsp;|&nbsp; Active (single-core 128-bit data access): <code>87.9 mA &times; 3.3 V = 0.29007 W</code> &nbsp;|&nbsp; <b>&Delta;P = 0.13299 W</b><br/>
&bull; Idle baseline (never sleeps during USB streaming): <code>0.15708 W &times; 300 s = 47.1240 J</code><br/>
&bull; Incremental active energy (76.3926 s busy): <code>0.13299 W &times; 76.3926 s = 10.1595 J</code> (of which MFCC+models+rules = <b>3.8051 J</b>)<br/>
&bull; <b>Estimated total chip energy per 300 s day: <code>57.2835 J</code> (~57.28 J).</b>
</div>
<p class="small">These are datasheet reference figures, not bench-measured current. They exclude laptop energy, USB-UART bridge/LED dev-board overhead, and note that PSRAM access (avoided here by SRAM placement) increases real current draw. Because the chip stays awake waiting for USB bytes, 82.3% of estimated energy is the idle floor rather than AI compute.</p>

<h3>Battery Life Reasoning &amp; Assignment 1 Blind Spot</h3>
<p>On a real battery-powered doorbell, higher CPU busy time increases average current draw whenever the processor is awake (though here SRAM+SIMD keeps both models combined at just <b>0.66%</b> of the 300 s stream &mdash; far smaller than MFCC 8.88% and framing 15.93%), while more visitors cause extra radio wake-ups, notifications, and awake windows. Our Assignment 1 <code>BatteryNet</code> predicts <code>days_left</code> purely from <code>battery_v, temp_c, rings_per_day, wifi_rssi_dbm, age_months</code>. It <b>sees visitor count</b> (<code>days_left</code> dropped smoothly from <code>7.0 &rarr; 6.0 &rarr; 4.5</code> days across Day 2 as visitors accumulated) but <b>cannot directly observe compute utilization, kernel speedups, or memory placement</b> &mdash; so reducing model runtime from 4.3 ms to 0.69 ms does not change its prediction unless retrained with power/duty-cycle features.</p>

<!-- ============================ PAGE 7 ============================ -->
<div class="pb"></div>
<h2>7. Hub Integration, Limitations &amp; Responsible AI</h2>

<h3>Live Assignment 1 &amp; Hub Verification</h3>
<p>The unmodified Assignment 1 FastAPI server (<code>127.0.0.1:8001</code>, Team 2, 1,281 params, val MAE 3.98 days) answered <code>/health</code> and <code>/predict</code> (sample <code>66.94</code> days). The hub (<code>127.0.0.1:8000</code>, <code>A1_MOCK=0</code>, <code>HUB_LM=none</code>) was verified by <code>test_hub.py</code> (saved separately in <code>hub_integration_test.json</code>) across all 9 deterministic templates, normal/low/unavailable battery states, and a live DND toggle sequence.</p>
<ul>
  <li><b>Reply improvements (<code>hub/reply.py</code>):</b> Concise, deterministic templates include exact visitor count (singular/plural) and estimated battery days (or <i>&ldquo;Battery estimate unavailable.&rdquo;</i> when unreachable). Held <code>ring</code> and held <code>message</code> emit distinct messages, and <code>urgent</code> explicitly avoids overclaiming (<i>&ldquo;Urgent gesture detected (not verified as an emergency); please check the door.&rdquo;</i>).</li>
  <li><b>Day 2 Baseline (<code>run_02_day2_baseline.json</code>):</b> 39/39 live replies, 0 errors, avg 22.1 ms from board decision (max 45.0 ms). DND toggled ON at 150.0 s (and stayed stuck because the 167.48 s toggle was missed), holding <b>3 messages</b> (214.59 s, 238.20 s, 285.20 s; <code>notified=False</code>); 35 notified.</li>
  <li><b>Day 2 Final (<code>run_02_day2_final.json</code>):</b> 44/44 live replies, 0 errors, avg 18.8 ms (max 44.8 ms). DND toggled ON at 150.0 s and <b>OFF at 168.20 s</b> (both <code>notified=False</code>), so all 42 remaining decisions notified normally with 0 held.</li>
</ul>

<p><b>Sample Day 2 Final hub reply:</b> <span class="mono">&ldquo;Urgent gesture detected (not verified as an emergency); please check the door. Today: 2 visitors. Battery estimate: ~5.5 days left. Charge soon.&rdquo;</span> (15 ms after board decision, source: <code>A1 server http://127.0.0.1:8001</code>).</p>

<h3>Remaining Limitations</h3>
<ul>
  <li>Day 2 word recall is 0.86 (12/14; 2 missed, 2 false), and <code>ring</code> is 1/2 on Day 2 (3/4 on Day 1).</li>
  <li><code>tilt</code> (DND) is still misclassified as <code>circle</code> twice on Day 2 (2/4 recall).</li>
  <li><code>false_wakes_per_hour</code> is 24.0 (2 false visitors per 300 s scene) on Day 1 Final and both Day 2 runs.</li>
  <li>Board never enters light/deep sleep during continuous USB streaming; real battery life depends on hardware duty-cycling.</li>
</ul>

<h3>Responsible AI (Specific to Our Doorbell)</h3>
<ol>
  <li><b>Ignored real visitor vs false &ldquo;urgent&rdquo; alert:</b> Ignoring a real visitor (e.g., Day 1 at 260.45 s) harms the <i>visitor</i> (wasted trip, missed delivery) and slightly inconveniences the owner. A false <code>urgent</code> alert harms the <i>owner</i> by triggering anxiety, interrupting sleep/work, and eroding trust (alert fatigue) &mdash; potentially causing them to mute real emergencies later. We traded these off by keeping <b>0 false urgent alerts</b> across all four hardware runs while lifting Day 1 urgent recall from 0/2 &rarr; 1/2 and Day 2 from 2/3 &rarr; 3/3 using <code>circle_need=3</code>, accepting a small increase in harmless wake-ups on Day 1 (12 &rarr; 24/h) rather than lowering thresholds globally.</li>
  <li><b>Sending detections instead of raw audio:</b> Keeping 16 kHz audio on the ESP32-S3 transmits only <b>2,338 B/day</b> instead of <b>9.6 MB/day</b>, protecting neighbours' and visitors' private conversations from leaving the home, reducing network exposure, and preventing silent eavesdropping. The cost is <b>debugging opacity and lost auditability</b>: when Day 2 Final misclassified <code>on</code> as <code>stop</code> at 273.99 s, we cannot replay the raw audio from the hub to diagnose whether the mic clipped, a passer-by spoke over the visitor, or the MFCC model erred. It also blocks cloud-side retraining on hard real-world examples without explicit user consent.</li>
  <li><b>What the owner reply could say wrongly, and how we stop it:</b> An unconstrained language model could hallucinate visitor identities, invent parcel deliveries, exaggerate confidence, or claim an actual emergency from a single <code>shake</code> gesture. We prevent this by running deterministic, auditable templates (<code>HUB_LM=none</code>), phrasing <code>urgent</code> strictly as an unverified gesture, grounding every number (visitor count, battery days) directly in hub/Assignment 1 state, and explicitly stating <i>&ldquo;Battery estimate unavailable.&rdquo;</i> whenever the Assignment 1 server cannot be reached.</li>
  <li><b>Who synthetic training data could fail for:</b> Both models were trained on synthetic Team 02 voices and motion trajectories rather than diverse real households. In real life, the word model could fail for <b>children, older adults, non-native accents, whispered or hoarse speech, speech impediments</b>, and outdoor wind/traffic/rain noise. The gesture model could fail for <b>wheelchair users, people with tremors or limited arm mobility, shorter/taller visitors, heavy winter coats, or left-handed gestures</b>, and could falsely wake from pets, swaying branches, or door vibrations.</li>
</ol>

<!-- ============================ PAGE 8 ============================ -->
<div class="pb"></div>
<h2>8. Contributions, LLM Log, Demo Commands &amp; References</h2>

<h3>Individual Contributions (Team 02 &mdash; Edge experts)</h3>
<p class="small"><i>Flagged for final team confirmation prior to viva / submission.</i></p>
<table>
  <tr><th>Member</th><th>Assigned Component &amp; Viva Ownership</th></tr>
  <tr><td>Ajay Balaji Srinivas</td><td>Audio MFCC pipeline (A2), word model training &amp; PTQ8 export, Day 1/2 word error analysis.</td></tr>
  <tr><td>Anika U Bhat</td><td>Gesture model (A3/A4), raw probability trace analysis, <code>circle_need=3</code> design &amp; regression tests.</td></tr>
  <tr><td>Atul Roshan Naik</td><td>Native USB CRC race diagnosis &amp; fix (<code>board_link.py</code>), SRAM+SIMD benchmarking, <code>play_scene.py</code> flags, cost &amp; energy analysis.</td></tr>
  <tr><td>Sahasra Vankadara</td><td>Assignment 1 battery server integration, <code>hub/reply.py</code> &amp; DND tests, Day 2 evaluation &amp; responsible AI.</td></tr>
</table>

<h3>Concise LLM Usage Log</h3>
<table>
  <tr><th>Area</th><th>Assistance Requested</th><th>Issues / Limitations Encountered</th><th>Verification &amp; Correction</th></tr>
  <tr>
    <td>USB CRC Debugging</td>
    <td>Isolating 20–21 bad CRCs on <code>COM10</code> despite exact byte count.</td>
    <td>Initial buffer/write-split hypotheses did not fix the corruption.</td>
    <td>Wrote 5-case hardware probe; proved <code>pyserial</code> <code>timeout</code> mutation caused 65 bad CRCs/10 s. Removed mutation; verified 0 errors over 60 s &amp; 300 s.</td>
  </tr>
  <tr>
    <td>Quantisation &amp; Export</td>
    <td>Notebook automation and executing PTQ8 models via Assignment 3/4 venv.</td>
    <td><code>export_model.py</code> raised <code>SyntaxError</code> on Python 3.11.9 (nested f-string quotes).</td>
    <td>Exported headers with system Python 3.14.0; verified 98% float agreement in cell 4 and inspected exported C headers.</td>
  </tr>
  <tr>
    <td>Tuning &amp; Firmware</td>
    <td>Cached Day 1 sweep, 5-phase check, and <code>circle_need</code> firmware/twin patch.</td>
    <td><code>gest_hop=15</code> looked best (F1 0.909) at offset 0 but varied down to 0.759 across phases; first 300 s run hit 30 s reader timeout during 29.74 s quiet gap.</td>
    <td>Adopted phase-robust <code>circle_need=3</code>; raised idle timeout to 60 s; passed 7 unit tests and bit-exact Day 1 &amp; Day 2 hardware runs.</td>
  </tr>
  <tr>
    <td>Hub &amp; Report</td>
    <td>Template replies, DND tests, cost accounting, figures, and PDF layout.</td>
    <td><code>bytes_out</code> excludes the final <code>S</code> summary frame; Assignment 1 does not expose compute utilization.</td>
    <td>Verified every figure against raw JSONs, <code>features.h</code>, and <code>mlp.h</code>; visually inspected all 8 rendered PDF pages.</td>
  </tr>
</table>

<h3>Live Demo Readiness (Unseen Day &lt;N&gt; on COM10)</h3>
<p>Three terminals are required (using frozen <code>FINAL_CONFIG.json</code>, PTQ8 SRAM+SIMD, <code>circle_need=3</code>, real A1 server):</p>
<div class="box mono">
# Terminal 1 &mdash; Assignment 1 Battery Server (port 8001, PowerShell)<br/>
cd edge_ai_assignment1; python -m uvicorn app.main:app --host 127.0.0.1 --port 8001<br/><br/>
# Terminal 2 &mdash; Project Hub (port 8000, PowerShell)<br/>
Remove-Item Env:A1_DIR -ErrorAction SilentlyContinue; $env:A1_URL="http://127.0.0.1:8001"; $env:A1_MOCK="0"; $env:HUB_LM="none"<br/>
cd edge_ai_project; python -m uvicorn hub.app:app --host 127.0.0.1 --port 8000<br/><br/>
# Terminal 3 &mdash; Verify health &amp; run instructor's unseen day (reproducible helper script)<br/>
cd edge_ai_project; .\\run_demo.ps1 -Day &lt;N&gt; -Port COM10
</div>

<h3>Key Repository Artifacts</h3>
<p class="small"><code>project_models.ipynb</code> (executed, outputs saved) &middot; <code>model_word.npz</code> / <code>model_gesture.npz</code> &middot; <code>doorbell_system/</code> (exact uploaded sketch + headers) &middot; <code>hub/</code> (<code>app.py</code>, <code>reply.py</code>) &middot; <code>board_check.json</code> &middot; <code>FINAL_CONFIG.json</code> &middot; <code>cost_breakdown.csv</code> &middot; <code>day1_tuning.csv</code> &middot; <code>run_02_baseline_020109.json</code> &middot; <code>run_02_final.json</code> &middot; <code>run_02_day2_baseline.json</code> &middot; <code>run_02_day2_final.json</code> &middot; <code>hub_integration_test.json</code> &middot; <code>test_circle_need.py</code> &middot; <code>test_hub.py</code> &middot; <code>EXPERIMENT_LOG.md</code>.</p>

<h3>References</h3>
<ol class="small">
  <li>Espressif Systems, <i>ESP32-S3 Series Datasheet v2.2</i>, Table 5-9: &ldquo;Current Consumption in Active and Idle Modes,&rdquo; pp. 67&ndash;68. <span class="mono">https://documentation.espressif.com/esp32_s3_datasheet_en.pdf</span></li>
  <li>AI255TBD Edge AI Course Project Brief, <i>The Complete Smart Doorbell</i>, 19 December 2026.</li>
  <li>Espressif Systems, <i>ESP-NN Optimized Neural Network Library</i> (bundled with Arduino-ESP32 core 3.x).</li>
  <li>Team 02 Assignments 1&ndash;4 repository artifacts (<code>edge_ai_assignment1</code>, <code>edge_ai_assignment2</code>, <code>edge_ai_assignment3_4</code>).</li>
</ol>

</body></html>"""

out_pdf = os.path.join(PROJ, "team_02_course_project_report.pdf")
html_path = os.path.join(PROJ, "_report_tmp.html")
with open(html_path, "w", encoding="utf-8") as f:
    f.write(HTML)

# Render HTML+CSS with fitz.Story onto A4 pages with footer page numbers
mediabox = fitz.paper_rect("a4")
margin = 34
where = mediabox + (margin, margin, -margin, -margin - 12)
archive = fitz.Archive(PROJ)

tmp_raw = out_pdf + ".raw"
writer = fitz.DocumentWriter(tmp_raw)
story = fitz.Story(html=HTML, user_css=None, archive=archive)
more = 1
pages = 0
while more:
    dev = writer.begin_page(mediabox)
    more, _ = story.place(where)
    story.draw(dev)
    writer.end_page()
    pages += 1
writer.close()
del writer

# Stamp clean footer page numbers using fitz.open
doc = fitz.open(tmp_raw)
total = len(doc)
for i, page in enumerate(doc, 1):
    rect = page.rect
    page.insert_text(fitz.Point(margin, rect.height - 16),
                     "Team 02 (Edge experts) — The Complete Smart Doorbell",
                     fontsize=7.2, color=(0.35, 0.40, 0.48))
    page.insert_text(fitz.Point(rect.width - margin - 46, rect.height - 16),
                     f"Page {i} of {total}",
                     fontsize=7.2, color=(0.35, 0.40, 0.48))
doc.save(out_pdf, garbage=4, deflate=True)
doc.close()
for p in (tmp_raw, html_path):
    if os.path.exists(p): os.remove(p)

print(f"Generated {out_pdf}: {total} pages, {os.path.getsize(out_pdf):,} bytes")
