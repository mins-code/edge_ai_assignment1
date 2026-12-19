"""Reproducible cost breakdown, energy estimate, run consolidation, and figures for Team 02."""
import csv
import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

PROJ = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJ)
from score_scene import score

# ------------------------------------------------------------------ 1. Load evidence
d1_base = json.load(open(os.path.join(PROJ, "run_02_baseline_020109.json")))
d1_final = json.load(open(os.path.join(PROJ, "run_02_final.json")))
d2_base = json.load(open(os.path.join(PROJ, "run_02_day2_baseline.json")))
d2_final = json.load(open(os.path.join(PROJ, "run_02_day2_final.json")))
d1_truth = json.load(open(os.path.join(PROJ, "scene_02_truth.json")))
d2_truth = json.load(open(os.path.join(PROJ, "scene_02_day2_truth.json")))
bcheck = json.load(open(os.path.join(PROJ, "board_check.json")))
fcfg = json.load(open(os.path.join(PROJ, "FINAL_CONFIG.json")))
hub_test = json.load(open(os.path.join(PROJ, "hub_integration_test.json")))

# ------------------------------------------------------------------ 2. Source-derived memory accounting
# features.h (FeatCfg: fs=16000, win=480, hop=320, nfft=512, mels=40, mfcc=13, nb=257)
feat_win, feat_nfft, feat_mels, feat_mfcc = 480, 512, 40, 13
feat_nb = feat_nfft // 2 + 1
feat_arrays = {
    "window": feat_win * 4,
    "re": feat_nfft * 4,
    "im": feat_nfft * 4,
    "pw": feat_nb * 4,
    "melw": feat_mels * feat_nb * 4,
    "melv": feat_mels * 4,
    "cosT": (feat_nfft // 2) * 4,
    "sinT": (feat_nfft // 2) * 4,
    "dct": feat_mfcc * feat_mels * 4,
}
feat_heap_bytes = sum(feat_arrays.values())
assert feat_heap_bytes == 52452, f"Expected 52452, got {feat_heap_bytes}"
feat_temp_edge_bytes = (feat_mels + 2) * 8  # freed inside begin()

# Input/sliding windows (doorbell_system.ino)
fbuf_bytes = 480 * 4          # 1920 B
word_win_bytes = 49 * 13 * 4  # 2548 B
gest_win_bytes = 100 * 6 * 4  # 2400 B

# Model weights, biases, alignment & metadata (mlp.h + exported headers)
word_sizes = [637, 64, 32, 6]
gest_sizes = [600, 64, 32, 6]

def mlp_bytes(sizes):
    raw_wb = sum(sizes[i] * sizes[i + 1] * 1 + sizes[i + 1] * 4 for i in range(len(sizes) - 1))
    alloc = raw_wb + 32 * (len(sizes) - 1)  # mlpPlace: need = mlpWeightBytes + 32 * nLayers
    return raw_wb, alloc

word_wb, word_alloc = mlp_bytes(word_sizes)
gest_wb, gest_alloc = mlp_bytes(gest_sizes)
assert word_wb == d2_final["info"]["word_bytes"] == 43416
assert gest_wb == d2_final["info"]["gesture_bytes"] == 41048

word_flash_meta = (13 + 13 + 2 + 4) * 4   # MU, SD, REQUANT, SIZES
gest_flash_meta = (6 + 6 + 2 + 4) * 4
shared_act_bytes = 2 * 1024               # alignas(16) static int8_t bufA[1024], bufB[1024]
crc_table_bytes = 256 * 4                 # 1024 B
rx_frame_buf_bytes = 9 + 2048 + 4         # 2061 B
usb_rx_ring_bytes = 32768                 # Serial.setRxBufferSize(32768)

# Measured heap availability deltas from board_check.json / run JSONs
sram_before_place = bcheck["info"]["sram_free"]     # 294,680 B (flash/c, pre-place)
sram_after_place = d2_final["info"]["sram_free"]    # 209,712 B (both models in SRAM)
sram_largest_before = bcheck["info"]["sram_largest"]  # 237,556 B
sram_largest_after = d2_final["info"]["sram_largest"] # 151,540 B
sram_delta = sram_before_place - sram_after_place   # ~84,968 B (alloc + malloc headers + circle_need build diff)

# ------------------------------------------------------------------ 3. Energy constants (ESP32-S3 Datasheet v2.2 Table 5-9, pp. 67-68)
V_SUPPLY = 3.3
I_IDLE_MA = 47.6          # WAITI, 240 MHz, peripheral clocks enabled
I_ACTIVE_MA = 87.9        # Single-core 128-bit data access, 240 MHz, peripheral clocks enabled
P_IDLE = (I_IDLE_MA / 1000.0) * V_SUPPLY          # 0.15708 W
P_ACTIVE = (I_ACTIVE_MA / 1000.0) * V_SUPPLY      # 0.29007 W
P_DELTA = P_ACTIVE - P_IDLE                       # 0.13299 W
STREAM_S = 300.0

# ------------------------------------------------------------------ 4. Cost breakdown from Day 2 Final
sm = d2_final["summary"]
hr = d2_final["hub_replies"]
n_events = sm["events"]
n_actions = sm["actions"]
assert len(hr) == n_actions == 44

audio_raw_bytes = sm["audio_samples"] * 2         # 9,600,000 B
imu_raw_bytes = sm["imu_samples"] * 12            # 180,000 B
frame_ovh_bytes = 30001 * 13                      # 390,013 B (incl. 13 B 'E' frame)
assert audio_raw_bytes + imu_raw_bytes + frame_ovh_bytes == sm["bytes_in"]
expected_vc_out = n_events * (13 + 14) + n_actions * (13 + 7)
assert expected_vc_out == sm["bytes_out"], f"{expected_vc_out} != {sm['bytes_out']}"

batt_ms = [x["timings_ms"]["battery"] for x in hr if "timings_ms" in x] if "timings_ms" in hr[0] else []
rt_ms = [x["round_trip_ms"] for x in hr]
fb_ms = [x["from_board_ms"] for x in hr]

# Pull exact battery & reply timings from hub_integration_test if not stored per-event by play_scene.py
hub_sample_batt = [x["timings_ms"]["battery"] for x in hub_test["dnd_sequence"]]
hub_sample_reply = [x["timings_ms"]["reply"] for x in hub_test["dnd_sequence"]]

def row(stage, where, mem_bytes, mem_loc, time_us, runs, runs_per_s, total_ms, is_board_stage=True, note=""):
    cpu_pct = (total_ms / 1000.0 / STREAM_S * 100.0) if is_board_stage else None
    inc_j = (total_ms / 1000.0) * P_DELTA if is_board_stage else None
    return {
        "stage": stage,
        "where": where,
        "memory_bytes": mem_bytes,
        "memory_location": mem_loc,
        "time_per_run_us": round(time_us, 2) if time_us is not None else "",
        "runs": runs if runs is not None else "",
        "runs_per_s": round(runs_per_s, 3) if runs_per_s is not None else "",
        "total_time_ms": round(total_ms, 2) if total_ms is not None else "",
        "cpu_share_pct": round(cpu_pct, 3) if cpu_pct is not None else "",
        "incremental_energy_j": round(inc_j, 4) if inc_j is not None else "",
        "note": note,
    }

feat_ms = sm["feat_total_us"] / 1000.0
word_ms = sm["word_total_us"] / 1000.0
gest_ms = sm["gest_total_us"] / 1000.0
det_ms = sm["detect_total_us"] / 1000.0
send_ms = sm["send_total_us"] / 1000.0
busy_ms = sm["busy_total_us"] / 1000.0
frame_ms = max(busy_ms - (feat_ms + word_ms + gest_ms + det_ms + send_ms), 0.0)

det_runs = sm["word_runs"] + sm["gest_runs"]
send_runs = n_events + n_actions

cost_rows = [
    row("MFCC features (A2)", "board", feat_heap_bytes + fbuf_bytes, "SRAM (52,452 B heap + 1,920 B fbuf)",
        sm["feat_total_us"] / sm["feat_frames"], sm["feat_frames"], sm["feat_frames"] / STREAM_S, feat_ms, True,
        "Dynamic FeaturePipeline arrays verified from features.h; temp 336 B edge[] freed in begin()"),
    row("Word model (A3)", "board", word_alloc + word_win_bytes, "SRAM (43,512 B alloc + 2,548 B win; +128 B Flash meta)",
        sm["word_total_us"] / sm["word_runs"], sm["word_runs"], sm["word_runs"] / STREAM_S, word_ms, True,
        "43,416 B W+B + 96 B align; Flash rodata copy remains; shares 2,048 B bufA/bufB"),
    row("Gesture model (A4)", "board", gest_alloc + gest_win_bytes, "SRAM (41,144 B alloc + 2,400 B win; +72 B Flash meta)",
        sm["gest_total_us"] / sm["gest_runs"], sm["gest_runs"], sm["gest_runs"] / STREAM_S, gest_ms, True,
        "41,048 B W+B + 96 B align; Flash rodata copy remains; shares 2,048 B bufA/bufB"),
    row("Shared activation buffers", "board", shared_act_bytes, "SRAM (bufA[1024] + bufB[1024], shared)",
        None, None, None, 0.0, False,
        "Static int8_t buffers shared by word and gesture models (counted once, not doubled)"),
    row("Detection + door rules", "board", 64, "SRAM (Detector/Door structs, approx)",
        sm["detect_total_us"] / det_runs, det_runs, det_runs / STREAM_S, det_ms, True,
        "Includes circle_need=3 check; max 6 us"),
    row("Sending results", "board", 40, "SRAM (stack frames hdr/p/q)",
        sm["send_total_us"] / send_runs, send_runs, send_runs / STREAM_S, send_ms, True,
        f"{n_events} V-frames (27 B) + {n_actions} C-frames (20 B); excludes final S summary frame"),
    row("Framing, CRC, buffers", "board", crc_table_bytes + rx_frame_buf_bytes + usb_rx_ring_bytes,
        "SRAM (1,024 B crcTable + 2,061 B buf + 32,768 B USB RX)",
        frame_ms * 1000.0 / 30001, 30001, 30001 / STREAM_S, frame_ms, True,
        "Includes residual loop/CRC/USB read overhead"),
    row("Total busy", "board", "", "SRAM total accounted above (excl. stack/SDK)",
        None, None, None, busy_ms, True,
        f"E_idle={P_IDLE*STREAM_S:.4f} J + E_inc={busy_ms/1000*P_DELTA:.4f} J = {P_IDLE*STREAM_S + busy_ms/1000*P_DELTA:.4f} J"),
    row("USB communication", "USB", sm["bytes_out"], "bytes/day out (10,170,013 B in)",
        None, 30001, 30001 / STREAM_S, None, False,
        f"In: {audio_raw_bytes:,} B audio + {imu_raw_bytes:,} B IMU + {frame_ovh_bytes:,} B framing. Out: {sm['bytes_out']:,} B V+C (excludes S summary frame)"),
    row("Battery model (A1)", "laptop", "", "Laptop RAM (1,281 params PyTorch)",
        np.mean(hub_sample_batt) * 1000.0, n_actions, n_actions / STREAM_S, None, False,
        f"Live HTTP round-trip to hub avg {np.mean(rt_ms):.1f} ms (max {max(rt_ms):.1f} ms); A1 isolated avg {np.mean(hub_sample_batt):.2f} ms"),
    row("Reply generation", "laptop", "", "Laptop RAM (deterministic templates)",
        np.mean(hub_sample_reply) * 1000.0, n_actions, n_actions / STREAM_S, None, False,
        "HUB_LM=none; template reply latency < 0.1 ms"),
]

csv_out = os.path.join(PROJ, "cost_breakdown.csv")
with open(csv_out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(cost_rows[0].keys()))
    w.writeheader()
    w.writerows(cost_rows)

# ------------------------------------------------------------------ 5. Consolidate 4 runs + errors
def summarize_run(label, r, truth):
    s = score(r, truth)
    a, w, g = s["actions"], s["word"], s["gesture"]
    f1 = 2 * a["recall"] * a["precision"] / max(a["recall"] + a["precision"], 1e-9)
    return {
        "label": label,
        "valid": r["valid"],
        "circle_need": r["info"].get("circle_need", 0),
        "audio_samples": r["summary"]["audio_samples"],
        "imu_samples": r["summary"]["imu_samples"],
        "bad_crc": r["summary"]["bad_crc"],
        "missing_frames": r["summary"]["missing_frames"],
        "bytes_in": r["summary"]["bytes_in"],
        "bytes_out": r["summary"]["bytes_out"],
        "busy_pct": round(100 * r["summary"]["busy_total_us"] / 1e6 / STREAM_S, 2),
        "word_r": w["recall"], "word_p": w["precision"], "word_ok": w["correct"], "word_true": w["true"], "word_dly": w["latency_avg_s"],
        "gest_r": g["recall"], "gest_p": g["precision"], "gest_ok": g["correct"], "gest_true": g["true"], "gest_dly": g["latency_avg_s"],
        "act_r": a["recall"], "act_p": a["precision"], "act_f1": round(f1, 3), "act_ok": a["correct"], "act_true": a["true"],
        "act_missed": a["missed"], "act_extra": a["false"], "act_dly": a["latency_avg_s"],
        "fw_h": s["false_wakes_per_hour"],
        "per_action": a["per_action"],
        "missed_events": {"word": w["missed_list"], "gesture": g["missed_list"]},
        "false_events": {"word": w["false_list"], "gesture": g["false_list"]},
        "missed_actions": a["missed_list"],
        "false_actions": a["false_list"],
    }

summary_data = {
    "memory": {
        "feat_arrays": feat_arrays,
        "feat_heap_bytes": feat_heap_bytes,
        "feat_temp_edge_bytes": feat_temp_edge_bytes,
        "fbuf_bytes": fbuf_bytes,
        "word_win_bytes": word_win_bytes,
        "gest_win_bytes": gest_win_bytes,
        "word_wb": word_wb,
        "word_alloc": word_alloc,
        "word_flash_meta": word_flash_meta,
        "gest_wb": gest_wb,
        "gest_alloc": gest_alloc,
        "gest_flash_meta": gest_flash_meta,
        "shared_act_bytes": shared_act_bytes,
        "crc_table_bytes": crc_table_bytes,
        "rx_frame_buf_bytes": rx_frame_buf_bytes,
        "usb_rx_ring_bytes": usb_rx_ring_bytes,
        "sram_before_place": sram_before_place,
        "sram_after_place": sram_after_place,
        "sram_largest_before": sram_largest_before,
        "sram_largest_after": sram_largest_after,
        "sram_delta": sram_delta,
        "psram_size": d2_final["info"]["psram_size"],
        "psram_free": d2_final["info"]["psram_free"],
    },
    "energy": {
        "v_supply": V_SUPPLY,
        "i_idle_ma": I_IDLE_MA,
        "i_active_ma": I_ACTIVE_MA,
        "p_idle_w": round(P_IDLE, 5),
        "p_active_w": round(P_ACTIVE, 5),
        "p_delta_w": round(P_DELTA, 5),
        "e_idle_j": round(P_IDLE * STREAM_S, 4),
        "e_active_inc_j": round((busy_ms / 1000.0) * P_DELTA, 4),
        "e_total_j": round(P_IDLE * STREAM_S + (busy_ms / 1000.0) * P_DELTA, 4),
        "e_ai_only_j": round(((feat_ms + word_ms + gest_ms + det_ms) / 1000.0) * P_DELTA, 4),
    },
    "usb": {
        "audio_raw_bytes": audio_raw_bytes,
        "imu_raw_bytes": imu_raw_bytes,
        "frame_ovh_bytes": frame_ovh_bytes,
        "bytes_in": sm["bytes_in"],
        "bytes_out_vc": sm["bytes_out"],
        "events_v_bytes": n_events * 27,
        "actions_c_bytes": n_actions * 20,
        "reduction_ratio": round(audio_raw_bytes / sm["bytes_out"], 1),
    },
    "runs": [
        summarize_run("Day 1 Baseline", d1_base, d1_truth),
        summarize_run("Day 1 Final", d1_final, d1_truth),
        summarize_run("Day 2 Baseline", d2_base, d2_truth),
        summarize_run("Day 2 Final", d2_final, d2_truth),
    ],
}
with open(os.path.join(PROJ, "analysis_summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary_data, f, indent=2)

# ------------------------------------------------------------------ 6. Generate Figures
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10.5, "axes.titleweight": "bold"})

# Figure 1: System Architecture Diagram
fig, ax = plt.subplots(figsize=(9.5, 3.0))
ax.set_xlim(0, 10); ax.set_ylim(0, 3.2); ax.axis("off")

def box(x, y, w, h, title, body, fc, ec):
    p = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.12",
                                facecolor=fc, edgecolor=ec, linewidth=1.8)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h - 0.30, title, ha="center", va="center", fontsize=9.5, fontweight="bold", color=ec)
    ax.text(x + w / 2, y + h / 2 - 0.14, body, ha="center", va="center", fontsize=7.6, color="#222222", linespacing=1.35)

box(0.25, 0.45, 2.55, 2.25, "Laptop: Front Door",
    "play_scene.py\n300 s synthetic day\nAudio: 16 kHz int16 (320/tick)\nMotion: 50 Hz 6xint16 (1/tick)\n20 ms real-time tick\n\nFramed A5 5A + CRC32",
    "#eef4fb", "#1e5aa8")

box(3.55, 0.35, 2.9, 2.45, "ESP32-S3 N16R8 (240 MHz)",
    "doorbell_system.ino (ESP-NN)\n• MFCC-13 (A2): 50 Hz, 1.78 ms\n• Word PTQ8 (A3): SRAM+SIMD, 0.69 ms\n• Gesture PTQ8 (A4): SRAM+SIMD, 0.64 ms\n• Detector: thr=0.80, need=2\n  (circle_need=3), cool=2.0 s\n• Door rules: 6 s awake window\nTotal busy: 25.46% | USB CDC COM10",
    "#edf7f0", "#1f7a4c")

box(7.2, 0.45, 2.55, 2.25, "Laptop: Home Hub",
    "hub/app.py (:8000)\n• Visitor count & DND state\n• Holds ring/msg during DND\n• Urgent always notifies\n• Template replies (HUB_LM=none)\n\nA1 FastAPI (:8001)\nPyTorch BatteryNet (1,281 params)",
    "#fdf4e8", "#b36200")

ax.annotate("", xy=(3.48, 1.58), xytext=(2.82, 1.58), arrowprops=dict(arrowstyle="-|>", lw=2.0, color="#1e5aa8"))
ax.text(3.15, 2.02, "10.17 MB/day\n(audio+IMU\n+framing)", ha="center", va="center", fontsize=6.0, color="#1e5aa8",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85))

ax.annotate("", xy=(7.18, 1.58), xytext=(6.52, 1.58), arrowprops=dict(arrowstyle="-|>", lw=2.0, color="#1f7a4c"))
ax.text(6.85, 2.02, "2.34 KB/day\n(V/C frames;\nno raw audio)", ha="center", va="center", fontsize=6.0, color="#1f7a4c",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85))

ax.text(5.0, 0.12, "Fully offline over USB serial (no Wi-Fi, no cloud). Only detections ('V') and decisions ('C') leave the board.",
        ha="center", va="center", fontsize=7.5, color="#555555", style="italic")

plt.tight_layout(pad=0.3)
fig.savefig(os.path.join(PROJ, "fig_system_arch.png"), dpi=180, bbox_inches="tight")
plt.close(fig)

# Figure 2: Placement & Kernel Benchmarks (board_check.json)
fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.4), sharey=True)
configs = [("flash", "c"), ("flash", "ansi"), ("flash", "simd"),
           ("psram", "c"), ("psram", "ansi"), ("psram", "simd"),
           ("sram", "c"), ("sram", "ansi"), ("sram", "simd")]
labels = [f"{p.upper()}\n{k.upper()}" for p, k in configs]
x = np.arange(len(configs)); bw = 0.36
for ax, model, title in zip(axes, ("word", "gesture"), ("Word Model PTQ8 (43,416 B)", "Gesture Model PTQ8 (41,048 B)")):
    warm = [next(b["warm"]["avg_us"] for b in bcheck["bench"] if b["model"] == model and b["place"] == p and b["kernel"] == k) for p, k in configs]
    cold = [next(b["cold"]["avg_us"] for b in bcheck["bench"] if b["model"] == model and b["place"] == p and b["kernel"] == k) for p, k in configs]
    ax.bar(x - bw / 2, warm, bw, label="Warm", color="#2b6cb0")
    ax.bar(x + bw / 2, cold, bw, label="Cold (256 KB evict)", color="#63b3ed")
    ax.set_title(title)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.2)
    ax.grid(axis="y", alpha=0.3)
    # Highlight chosen SRAM+SIMD
    ax.annotate(f"{warm[-1]:.0f} µs", (x[-1] - bw / 2, warm[-1]), xytext=(0, 4),
                textcoords="offset points", ha="center", fontsize=7.2, fontweight="bold", color="#1a4731")
axes[0].set_ylabel("Latency per inference (µs)")
axes[0].legend(fontsize=8, loc="upper right")
fig.suptitle("ESP32-S3 Model Placement & Kernel Benchmarks (240 MHz, ESP-NN Enabled)", fontsize=10.5, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(os.path.join(PROJ, "fig_placement_bench.png"), dpi=180)
plt.close(fig)

# Figure 3: Day 1 & Day 2 Baseline vs Final Comparison
fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.4), sharey=True)
metrics = ["Action\nRecall", "Action\nPrecision", "Action\nF1", "Gesture\nRecall", "Urgent\nRecall", "Visitor\nRecall"]
for ax, (b_idx, f_idx, title) in zip(axes, ((0, 1, "Day 1 (Tuning Scene, 35 Actions)"), (2, 3, "Day 2 (Held-Out Unseen, 45 Actions)"))):
    rb, rf = summary_data["runs"][b_idx], summary_data["runs"][f_idx]
    def vec(r):
        p = r["per_action"]
        return [r["act_r"], r["act_p"], r["act_f1"], r["gest_r"],
                p["urgent"]["correct"] / p["urgent"]["true"],
                p["visitor"]["correct"] / p["visitor"]["true"]]
    vb, vf = vec(rb), vec(rf)
    xm = np.arange(len(metrics)); wbar = 0.36
    b1 = ax.bar(xm - wbar / 2, vb, wbar, label="Baseline (circle_need=0)", color="#a0aec0")
    b2 = ax.bar(xm + wbar / 2, vf, wbar, label="Final (circle_need=3)", color="#2f855a")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=6.6)
    ax.set_xticks(xm); ax.set_xticklabels(metrics, fontsize=7.6)
    ax.set_ylim(0, 1.14); ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
axes[0].set_ylabel("Score (0 to 1)")
axes[0].legend(fontsize=7.8, loc="lower left")
fig.suptitle("Hardware Results: Frozen circle_need=3 vs Baseline (300 s, SRAM+SIMD)", fontsize=10.5, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(os.path.join(PROJ, "fig_day_comparison.png"), dpi=180)
plt.close(fig)

# Figure 4: Cost Breakdown (Board CPU Share & Incremental Active Energy, Day 2 Final)
stage_labels = ["Framing, CRC\n& Buffers", "MFCC\nFeatures (A2)", "Word Model\n(A3, PTQ8)", "Gesture Model\n(A4, PTQ8)", "Detection +\nRules", "Sending\nResults"]
stage_ms = [frame_ms, feat_ms, word_ms, gest_ms, det_ms, send_ms]
stage_pct = [m / 1000.0 / STREAM_S * 100.0 for m in stage_ms]
stage_j = [m / 1000.0 * P_DELTA for m in stage_ms]
colors = ["#4a5568", "#3182ce", "#2f855a", "#38a169", "#dd6b20", "#805ad5"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.2), sharey=True)
y = np.arange(len(stage_labels))
ax1.barh(y, stage_pct, color=colors)
for yi, p in zip(y, stage_pct):
    ax1.text(p + 0.3, yi, f"{p:.2f}%", va="center", fontsize=7.5)
ax1.set_yticks(y); ax1.set_yticklabels(stage_labels, fontsize=8)
ax1.invert_yaxis(); ax1.set_xlabel("Share of 300 s Stream (%)")
ax1.set_title("Board CPU Utilization (Total: 25.46%)")
ax1.set_xlim(0, max(stage_pct) * 1.24); ax1.grid(axis="x", alpha=0.3)

ax2.barh(y, stage_j, color=colors)
for yi, jv in zip(y, stage_j):
    ax2.text(jv + 0.12, yi, f"{jv:.3f} J", va="center", fontsize=7.5)
ax2.set_xlabel("Incremental Active Energy (J)")
ax2.set_title(f"Incremental Energy (Total: {sum(stage_j):.2f} J + {P_IDLE*STREAM_S:.2f} J idle)")
ax2.set_xlim(0, max(stage_j) * 1.24); ax2.grid(axis="x", alpha=0.3)

fig.suptitle("Day 2 Final Cost & Datasheet Energy Estimate (ESP32-S3, 240 MHz, 3.3 V)", fontsize=10.5, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(os.path.join(PROJ, "fig_cost_energy.png"), dpi=180)
plt.close(fig)

print(f"Wrote {csv_out}")
print(f"Wrote analysis_summary.json")
print(f"Energy check: E_idle={P_IDLE*STREAM_S:.4f} J, E_inc={busy_ms/1000*P_DELTA:.4f} J, E_total={P_IDLE*STREAM_S + busy_ms/1000*P_DELTA:.4f} J")
print(f"Memory check: FeaturePipeline heap = {feat_heap_bytes:,} B | word_wb={word_wb:,} B (alloc {word_alloc:,} B) | gest_wb={gest_wb:,} B (alloc {gest_alloc:,} B) | shared bufA/B={shared_act_bytes:,} B")
print(f"USB check: in={sm['bytes_in']:,} B (audio={audio_raw_bytes:,} + imu={imu_raw_bytes:,} + ovh={frame_ovh_bytes:,}) | out={sm['bytes_out']:,} B V+C (excludes final S frame)")
print("Saved 4 PNG figures.")
