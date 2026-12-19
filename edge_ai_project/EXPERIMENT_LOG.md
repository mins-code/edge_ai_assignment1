# Experiment Log — Team 02 (The Complete Smart Doorbell)

Hardware: ESP32-S3-DevKitC-1 N16R8, native USB CDC (`COM10`), 240 MHz, ESP-NN enabled.

---

## 2026-12-19 — Native USB (`COM10`) Streaming CRC Failure Investigation & Fix

### Observed Symptoms (Before Fix)

- `run_02_demo.json` (60 s, `COM10`): `bad_crc = 21`, `missing_frames = 20`, `audio_samples = 953,280 / 960,000`, `imu_samples = 3,000 / 3,000`, `bytes_in = 2,034,013` (`bytes_sent = 2,034,000` + 13 B `E` frame).
- `run_02_demo_retry.json` (60 s, `COM10`): `bad_crc = 20`, `missing_frames = 20`, `audio_samples = 953,600 / 960,000`, `imu_samples = 3,000 / 3,000`, `bytes_in = 2,034,013`.
- `run_02_transport_check.json` (15 s, `COM10`): `bad_crc = 6`, `missing_frames = 6`, `audio_samples = 238,080 / 240,000`, `imu_samples = 750 / 750`, `bytes_in = 508,513` (`bytes_sent = 508,500` + 13 B `E` frame).
- Prior attempts that did **not** fix the issue:
  - Increasing `Serial.setRxBufferSize()` from `4096` to `32768` before `Serial.begin()`.
  - Sending `A` and `M` frames in separate `b.s.write()` calls in `play_scene.py`.
  - Reconnecting the board and reducing terminal printing.

### Code Comparison vs Assignment 2

- **Firmware framing & CRC (`doorbell_system/doorbell_system.ino` vs `edge_ai_assignment2/doorbell_board_starter/doorbell_board_starter.ino`)**:
  - `crcInit()`, `crcRaw()`, magic hunting (`0xA5 0x5A`), length parsing, and `readBytes()` loop are identical.
- **Host frame construction (`board_link.py`)**:
  - `frame()` uses the same `0xA5 0x5A | kind | seq <I | len <H | payload | zlib.crc32 <I` format.
- **Key difference found in `board_link.py`**:
  - Assignment 2's `reader()` thread **never** mutated `self.ser.timeout` while streaming; it read using `self.ser.read(self.ser.in_waiting or 1)`.
  - Project `edge_ai_project/board_link.py` `Board.read_frame()` mutated `self.s.timeout` twice on every 0.1 s poll (`self.s.timeout = 0.1` ... `finally: self.s.timeout = old`) while the main thread simultaneously called `b.s.write()`.

### Controlled Hardware Diagnostics on `COM10` (No Firmware Changes)

1. **Non-determinism & zero-byte-loss check**:
   - Event `wall` timestamps in the three existing runs shifted by +20 ms at different points across runs (e.g., `run_02_transport_check.json` had zero loss until 4.39–5.79 s, whereas `run_02_demo.json` already lost a frame before 1.19 s).
   - `bytes_in == bytes_sent + 13` in all three runs, proving zero bytes were dropped or inserted.

2. **Payload & write-mode probe (5 s each, no concurrent reader thread)**:
   - Real `A`+`M` (10 ms gap, run #1 & #2): `bad_crc = 0`, `missing = 0`.
   - Zeroed 640 B `A`+`M`, real `A`-only, 60 B `A`-only, constant `0x42` 640 B `A`-only, 60 B chunked `A`-only: all `bad_crc = 0`, `missing = 0`.

3. **Concurrency probe (10 s each, 500 ticks, `COM10`)**:
   - `b2b no-thread`: `bad_crc = 0`, `missing = 0`, `audio = 160,000 / 160,000`.
   - `b2b WITH-thread` (original `read_frame`): `bad_crc = 8`, `missing = 7`, `audio = 157,440 / 160,000`.
   - `combined WITH-thread`: `bad_crc = 4`, `missing = 4`, `audio = 158,720 / 160,000`.
   - `gap1ms WITH-thread`: `bad_crc = 6`, `missing = 6`, `audio = 158,080 / 160,000`.
   - `gap10ms WITH-thread`: `bad_crc = 8`, `missing = 8`, `audio = 157,440 / 160,000`.

4. **Surgical isolation probe (10 s each, 500 ticks, `COM10`)**:
   - `nolock_settimeout_only` (toggle `b.s.timeout` every 5 ms while writing, no reads): **`bad_crc = 65`, `missing = 65`, `audio = 139,200 / 160,000`**.
   - `nolock_in_waiting_only`: `bad_crc = 0`, `missing = 0`, `audio = 160,000 / 160,000`.
   - `no_timeout_change`: `bad_crc = 0`, `missing = 0`, `audio = 160,000 / 160,000`.
   - `no_in_waiting`: `bad_crc = 0`, `missing = 0`, `audio = 160,000 / 160,000`.
   - `lock_in_waiting`: `bad_crc = 0`, `missing = 0`, `audio = 160,000 / 160,000`.

### Confirmed Root Cause

In `edge_ai_project/board_link.py`, `Board.read_frame()` mutated `self.s.timeout` (`0.1` then restore `old`) on every poll iteration from the background reader thread while the main thread called `b.s.write()`. On Windows with `pyserial` and native USB CDC (`COM10`), toggling `self.s.timeout` triggers port reconfiguration (`SetCommTimeouts` / `SetCommState`) concurrently with in-flight `WriteFile` transfers, corrupting payload bytes in transit without dropping bytes. Larger audio frames (`653 B`) were hit while tiny motion frames (`25 B`) escaped collision.

### Correction Applied

- **Modified file**: `edge_ai_project/board_link.py` (`Board.read_frame`, lines 78–83).
- Removed all `self.s.timeout` mutation from `Board.read_frame()`. It now polls `self.s.in_waiting`, calls `self.s.read(n)` when bytes are available, and sleeps `5 ms` otherwise.
- No firmware changes or re-upload were required.
- No CRC checks, validity checks, models, thresholds, scene data, or Assignments 1–4 were modified.
- All prior invalid run JSON files (`run_02_demo.json`, `run_02_demo_retry.json`, `run_02_transport_check.json`) were preserved.

### Verification Results (`COM10`, Real-Time `speed=1.0`, Demo Models)

| Run File | Duration | Valid | Audio Samples | Motion Samples | `frames_ok` | `bad_crc` | `bad_len` | `missing_frames` | `bytes_in` (`bytes_sent`) | `frames_dropped_from_board` | `resyncs` | Board Busy |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `run_02_demo.json` (before) | 60 s | No | 953,280 / 960,000 | 3,000 / 3,000 | 5,980 | 21 | 0 | 20 | 2,034,013 (2,034,000) | 0 | 0 | 28.81% |
| `run_02_demo_retry.json` (before) | 60 s | No | 953,600 / 960,000 | 3,000 / 3,000 | 5,981 | 20 | 0 | 20 | 2,034,013 (2,034,000) | 0 | 0 | 28.82% |
| `run_02_transport_check.json` (before) | 15 s | No | 238,080 / 240,000 | 750 / 750 | 1,495 | 6 | 0 | 6 | 508,513 (508,500) | 0 | 0 | 28.51% |
| `run_02_fix_verify_15s.json` (after) | 15 s | **Yes** | **240,000 / 240,000** | **750 / 750** | **1,501** | **0** | **0** | **0** | 508,513 (508,500) | **0** | **0** | 28.64% |
| `run_02_fix_verify_60s.json` (after) | 60 s | **Yes** | **960,000 / 960,000** | **3,000 / 3,000** | **6,001** | **0** | **0** | **0** | 2,034,013 (2,034,000) | **0** | **0** | 28.89% |

*Note: `bytes_in = bytes_sent + 13` because `play_scene.py` does not add the 13-byte `E` (end) frame to `sent_bytes`.*

---

## 2026-12-19 — Model Training, PTQ8 Quantisation, Header Export & Day 1 Digital Twin Baseline

### Environment Versions

- **Assignment 3/4 venv** (`edge_ai_assignment3_4/.venv`): Python `3.11.9`, NumPy `2.4.6`, PyTorch `2.15.0+cpu`, Matplotlib `3.11.2`, `nbformat 5.11.1`, `nbclient 0.11.0`, `nbconvert 7.17.2`, `ipykernel 7.4.0`.
- **Header exporter (`export_model.py`)**: Run with system Python `3.14.0` because `export_model.py` line 95 uses Python 3.12+ nested double-quoted f-string syntax (which raises a `SyntaxError` on Python 3.11.9).

### Quantiser Reuse & Verification

Copied verbatim from `edge_ai_assignment3_4/doorbell_gesture.ipynb` into `edge_ai_project/project_models.ipynb` (cell 3):
- `quantise_tensor`
- `calibrate`
- `quantise`
- `int_forward`
- `fake_quant`

Original rounding (`np.floor(x / scale + 0.5)`) and straight-through estimator behaviour were preserved unchanged.

Cell 4 test result:
- `all five functions work the way the board expects (8-bit agreement with float: 98%)`

### Model Selection Rationale

Initial baseline configurations set to `PTQ8` (`WORD_METHOD, WORD_BITS = 'ptq', 8` and `GEST_METHOD, GEST_BITS = 'ptq', 8`) to reuse the verified 8-bit integer pipeline compatible with ESP-NN on the ESP32-S3 while preserving full float-level accuracy as a clean baseline before any QAT/threshold tuning.

### Dataset Dimensions & Held-Out Accuracies

| Model | Architecture | Classes | Train Size | Test Size | Float Acc | PTQ8 Acc | Delta | `.npz` File & Size | Header File & Size | Params |
|---|---|---|---|---|---:|---:|---:|---|---|---:|
| Word (`model_word.npz`) | `637 -> 64 -> 32 -> 6` | `on, off, stop, go, _unknown, _silence` | `144 × 5 = 720` clips (`49 × 13` MFCC) | `72` clips | `0.931` | **`0.931`** | `0.000` | `model_word.npz` (`47,744 B`) | `doorbell_system/word_model.h` (`187,073 B`) | `43,110` |
| Gesture (`model_gesture.npz`) | `600 -> 64 -> 32 -> 6` | `idle, wave, circle, shake, knock, tilt` | `600` windows (`100 × 6` IMU) | `120` windows | `0.908` | **`0.917`** | `+0.009` | `model_gesture.npz` (`45,320 B`) | `doorbell_system/gesture_model.h` (`174,494 B`) | `40,742` |

### Exported Header Verification

- `doorbell_system/word_model.h`: `WORD_MODEL` = `ptq8`, `int8`, 8-bit weights, `{637, 64, 32, 6}`, 13 channels (`MU`/`SD`), labels `"on,off,stop,go,_unknown,_silence"`.
- `doorbell_system/gesture_model.h`: `GEST_MODEL` = `ptq8`, `int8`, 8-bit weights, `{600, 64, 32, 6}`, 6 channels (`MU`/`SD`), labels `"idle,wave,circle,shake,knock,tilt"`.

### Day 1 Digital Twin Baseline (Default Settings, `scene_02.npz`)

Executed `project_models.ipynb` cells 0–12 (stopped before threshold search cell 13 and Day 2 evaluation cell 15; both cells retained unexecuted):

- **Word**: recall `1.00` (15/15), precision `0.88`, missed `0`, false `2`, avg delay `0.533 s`
- **Gesture**: recall `0.78` (18/23), precision `0.78`, missed `5`, false `5`, avg delay `0.756 s`
- **ACTIONS**: recall `0.74` (26/35), precision `0.93`, missed `9`, wrong/extra `2`, avg delay `0.653 s`, false wake-ups/hour `12.0`
  - `cancel`: `4/4` correct, `0` false
  - `message`: `4/6` correct, `1` false
  - `ring`: `3/4` correct, `0` false
  - `urgent`: `0/2` correct, `0` false
  - `visitor`: `15/19` correct, `1` false

No firmware was uploaded and nothing was pushed to GitHub.

---

## 2026-12-19 — `board_check.json` Benchmarks & SRAM+SIMD Deployment Baseline (Day 1, 300 s)

### `board_check.json` Measurements (Both Models Uploaded, PTQ8, 240 MHz, ESP-NN Enabled)

Initial state (`flash` + `c` for both): `word_bytes = 43,416`, `gesture_bytes = 41,048` (combined `84,464 B`), `sram_free = 294,680 B`, `sram_largest = 237,556 B`, `psram_size = 8,388,608 B`, `psram_free = 8,115,756 B`, `placement_errors = []`.

| Model | Placement | Kernel | Warm avg (µs) | Warm min–max (µs) | Cold avg (µs) | Cold min–max (µs) |
|---|---|---|---:|---:|---:|---:|
| Word | `flash` | `c` | 4,312.75 | 4,310–4,317 | 4,319.63 | 4,317–4,324 |
| Word | `flash` | `ansi` | 3,042.50 | 3,041–3,047 | 3,049.06 | 3,048–3,054 |
| Word | `flash` | `simd` | 2,224.64 | 2,222–2,229 | 2,231.00 | 2,229–2,235 |
| Word | `sram` | `c` | 3,644.08 | 3,641–3,647 | 3,653.22 | 3,650–3,656 |
| Word | `sram` | `ansi` | 2,378.60 | 2,376–2,382 | 2,387.31 | 2,385–2,391 |
| **Word** | **`sram`** | **`simd`** | **683.70** | **680–686** | **692.51** | **689–695** |
| Word | `psram` | `c` | 4,123.73 | 4,121–4,128 | 4,129.39 | 4,128–4,134 |
| Word | `psram` | `ansi` | 2,851.65 | 2,847–2,854 | 2,856.43 | 2,852–2,859 |
| Word | `psram` | `simd` | 1,351.78 | 1,348–1,357 | 1,360.65 | 1,358–1,365 |
| Gesture | `flash` | `c` | 4,059.64 | 4,057–4,066 | 4,063.53 | 4,061–4,068 |
| Gesture | `flash` | `ansi` | 2,849.37 | 2,845–2,851 | 2,854.03 | 2,850–2,856 |
| Gesture | `flash` | `simd` | 2,080.27 | 2,077–2,088 | 2,097.81 | 2,096–2,102 |
| Gesture | `sram` | `c` | 3,421.67 | 3,419–3,425 | 3,427.87 | 3,425–3,431 |
| Gesture | `sram` | `ansi` | 2,225.94 | 2,224–2,230 | 2,231.28 | 2,230–2,235 |
| **Gesture** | **`sram`** | **`simd`** | **616.73** | **613–619** | **622.12** | **619–625** |
| Gesture | `psram` | `c` | 3,871.67 | 3,865–3,876 | 3,879.52 | 3,875–3,881 |
| Gesture | `psram` | `ansi` | 2,670.17 | 2,666–2,673 | 2,675.02 | 2,671–2,677 |
| Gesture | `psram` | `simd` | 1,247.84 | 1,245–1,253 | 1,257.85 | 1,256–1,262 |

### Deployment Rationale & `play_scene.py` Updates

- Both models fit simultaneously in internal SRAM (`84,464 B` combined vs `237,556 B` largest free block). `sram` + `simd` delivers **6.3× speedup** on the word model (`683.70 µs` vs `4,312.75 µs`) and **6.6× speedup** on the gesture model (`616.73 µs` vs `4,059.64 µs`), with minimal warm/cold variance (`< 9 µs`).
- Added optional `--word-place`, `--gesture-place`, `--word-kernel`, and `--gesture-kernel` flags to `play_scene.py`. Each issued `PLACE`/`KERNEL` response is checked for `OK`, and `INFO` is verified before `STREAM` to confirm simultaneous placement and kernel state.
- **Note on first 300 s attempt (`run_02_baseline.json`)**: aborted cleanly with `the board sent nothing for 30 s` because `scene_02_truth.json` contains a legitimate **29.74 s quiet gap** (`135.894 s` to `165.632 s`), which exceeds 30 s once detection latency is included. Raised the laptop reader idle timeout in `play_scene.py` from `30 s` to `60 s` without changing any CRC, sample, or validity checks.

### Simultaneous Placement Verification & Full 300 s Baseline (`COM10`, `speed=1.0`, Default Settings)

Default settings: `word_hop=10 word_thr=0.800 word_need=2 word_cool=1.00 gest_hop=10 gest_thr=0.800 gest_need=2 gest_cool=2.00 awake=6.00`.

Confirmed simultaneous `INFO` state in `run_02_baseline_020109.json`:
- `word_model = ptq8`, `word_place = sram`, `word_kernel = simd` (`43,416 B`)
- `gesture_model = ptq8`, `gesture_place = sram`, `gesture_kernel = simd` (`41,048 B`)
- `sram_free = 209,992 B`, `sram_largest = 151,540 B`, `psram_size = 8,388,608 B`, `psram_free = 8,115,756 B`

| Run File | Duration | Valid | Audio Samples | Motion Samples | `frames_ok` | `bad_crc` / `bad_len` / `missing` | `bytes_in` (`bytes_sent`) | `bytes_out` | Total Busy |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| `run_02_ptq8_sram_simd_check15.json` | 15 s | **Yes** | 240,000 / 240,000 | 750 / 750 | 1,501 | `0 / 0 / 0` | 508,513 (508,500) | 121 | 25.41% |
| `run_02_baseline_020109.json` | 300 s | **Yes** | 4,800,000 / 4,800,000 | 15,000 / 15,000 | 30,001 | `0 / 0 / 0` | 10,170,013 (10,170,000) | 1,640 | 25.47% |

#### Stage Timings (`run_02_baseline_020109.json`, 300 s stream)

- MFCC features: `26,641.0 ms` (`8.88%`, `14,999` frames, avg `1,776 µs`, max `4,692 µs`)
- Word model: `1,032.8 ms` (`0.34%`, `1,496` runs, avg `690 µs`, max `844 µs`)
- Gesture model: `948.6 ms` (`0.32%`, `1,491` runs, avg `636 µs`, max `1,170 µs`)
- Detection + door rules: `4.1 ms` (`0.00%`, max `7 µs`)
- Sending results: `2.1 ms` (`0.00%`)
- Framing, CRC, buffers: `47,793.1 ms` (`15.93%`)
- **TOTAL busy**: `76,421.6 ms` (`25.47%`)
- Laptop: `late_max_s = 0.079`, `frames_dropped_from_board = 0`, `resyncs = 0`

#### Scores (Bit-Exact Match with Day 1 Digital Twin)

- **Word**: recall `1.00` (`15/15`), precision `0.88`, missed `0`, false `2`, avg delay `0.533 s`
- **Gesture**: recall `0.78` (`18/23`), precision `0.78`, missed `5`, false `5`, avg delay `0.756 s`
- **ACTIONS**: recall `0.74` (`26/35`), precision `0.93`, missed `9`, wrong/extra `2`, avg delay `0.653 s`, false wake-ups/hour `12.0`
  - `cancel`: `4/4` correct, `0` false
  - `message`: `4/6` correct, `1` false
  - `ring`: `3/4` correct, `0` false
  - `urgent`: `0/2` correct, `0` false
  - `visitor`: `15/19` correct, `1` false

#### Most Significant Detection Errors

1. **`urgent` 0/2 (both missed)**:
   - `125.93 s`: true `shake` emitted a false `circle` (`0.94`) at `125.80 s` (causing a false `message`) before `shake` (`1.00`) at `127.80 s`.
   - `229.61 s`: true `shake` misclassified as `knock` (`0.83`) at `230.60 s` (causing a false `visitor`).
2. **Wake-up gesture misses/confusions cascading into lost word actions**:
   - `40.26 s`: `wave` → `circle` (`0.81`), missed `visitor` and cascading `message` (`on` at `42.58 s` heard while asleep).
   - `226.40 s`: `knock` → `circle` (`0.96`), missed `visitor`.
   - `260.45 s`: `knock` → `circle` (`0.99`), missed `visitor` and cascading `ring` (`go` at `264.44 s` heard while asleep).
   - `272.90 s`: `knock` missed completely, missed `visitor` and cascading `message` (`circle` at `277.00 s` fired while asleep).
3. **Two false `word:go` detections** (`5.59 s`, `87.39 s`, conf `1.00`) ignored because the doorbell was asleep.

---

## 2026-12-19 — Day 1 Digital Twin Gesture Parameter Sweep (Cached, PTQ8 SRAM+SIMD)

Used Day 1 (`scene_02.npz`) **only**; Day 2 was not generated, inspected, or evaluated. Precomputed MFCC features and cached `1,496` word runs (`word_hop=10`) and `14,901` gesture runs (`gest_hop=1`) in `2.87 s`. Verified exact reproduction of the hardware baseline (`word=1.00/0.88`, `gest=0.78/0.78`, `act=0.74/0.93`, `F1=0.826`, `urgent=0/2`, `visitor=15/19`, `fw/h=12.0`, `delay=0.653 s`).

CPU utilization estimated from measured `run_02_baseline_020109.json` timings: non-gesture busy `75.473 s` + `gest_runs × 636 µs` over `300 s`.

### Root Pattern from Raw Probability Traces

At baseline (`gest_hop=10`, `0.20 s` per step, `gest_need=2` = `0.20 s` agreement), several false detections are **short leading-edge transients** that fire `circle` or `knock` for 2 consecutive runs and put the detector into its `2.0 s` cooldown right as the true gesture enters the window:
- `40.26 s` (`wave`): leading edge emits `circle` `0.88, 0.82` (`40.20–40.40 s`), suppressing `wave` `0.99, 0.92, 1.00, 1.00, 1.00, 0.99` (`40.80–41.80 s`).
- `125.93 s` (`shake`): leading edge emits `circle` `1.00, 0.94` (`125.60–125.80 s`), firing a false `message` before `shake` (`1.00, 1.00`) dominates (`126.00–127.80 s`).
- `226.40 s` (`knock`): leading edge emits `circle` `0.93, 0.96` (`226.40–226.60 s`), suppressing `knock` `0.98, 0.99, 0.95` (`227.40–227.80 s`).
- `229.61 s` (`shake`): fires `knock` `1.00, 0.83` (`230.40–230.60 s`).
- `260.45 s` (`knock`): trailing edge emits `circle` `0.99, 0.99` (`262.40–262.60 s`).
- `272.90 s` (`knock`): never reaches 2 consecutive `knock >= 0.80` runs (`0.61` max).

### One-at-a-Time Sweep Results (`day1_tuning.csv`, `day1_tuning.png`)

| Candidate | `hop` | `thr` | `need` | `cool` | Word R/P | Gest R/P | Act R/P | **Act F1** | Urgent | Visitor | `fw/h` | Delay (s) | Gest/s | Est CPU % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`gest_hop=15`** | 15 | 0.80 | 2 | 2.0 | 1.00/0.88 | 0.87/0.91 | 0.86/0.97 | **0.909** | 1/2 | 17/19 | 12.0 | 0.723 | 3.3 | 25.37 |
| **`gest_thr=0.85`** | 10 | 0.85 | 2 | 2.0 | 1.00/0.88 | 0.83/0.86 | 0.80/0.97 | **0.875** | 0/2 | 16/19 | **0.0** | 0.669 | 5.0 | 25.47 |
| `gest_cool=2.5` | 10 | 0.80 | 2 | 2.5 | 1.00/0.88 | 0.78/0.82 | 0.77/0.96 | 0.857 | 1/2 | 15/19 | 12.0 | 0.639 | 5.0 | 25.47 |
| `gest_thr=0.90` | 10 | 0.90 | 2 | 2.0 | 1.00/0.88 | 0.78/0.86 | 0.74/0.96 | 0.839 | 0/2 | 15/19 | 0.0 | 0.702 | 5.0 | 25.47 |
| `gest_thr=0.70` | 10 | 0.70 | 2 | 2.0 | 1.00/0.88 | 0.78/0.78 | 0.74/0.93 | 0.826 | 0/2 | 15/19 | 12.0 | 0.614 | 5.0 | 25.47 |
| `gest_thr=0.75` | 10 | 0.75 | 2 | 2.0 | 1.00/0.88 | 0.78/0.78 | 0.74/0.93 | 0.826 | 0/2 | 15/19 | 12.0 | 0.637 | 5.0 | 25.47 |
| `baseline` | 10 | 0.80 | 2 | 2.0 | 1.00/0.88 | 0.78/0.78 | 0.74/0.93 | 0.826 | 0/2 | 15/19 | 12.0 | 0.653 | 5.0 | 25.47 |
| `gest_hop=8` | 8 | 0.80 | 2 | 2.0 | 1.00/0.88 | 0.74/0.77 | 0.71/0.96 | 0.820 | 1/2 | 14/19 | 12.0 | 0.625 | 6.2 | 25.55 |
| `gest_hop=5` | 5 | 0.80 | 2 | 2.0 | 1.00/0.88 | 0.74/0.74 | 0.71/0.96 | 0.820 | 0/2 | 14/19 | 12.0 | 0.615 | 9.9 | 25.79 |
| `gest_need=3` | 10 | 0.80 | 3 | 2.0 | 1.00/0.88 | 0.74/1.00 | 0.69/1.00 | 0.814 | 1/2 | 14/19 | 0.0 | 0.739 | 5.0 | 25.47 |
| `gest_cool=1.5` | 10 | 0.80 | 2 | 1.5 | 1.00/0.88 | 0.78/0.72 | 0.74/0.90 | 0.813 | 0/2 | 15/19 | 24.0 | 0.653 | 5.0 | 25.47 |
| `gest_cool=1.0` | 10 | 0.80 | 2 | 1.0 | 1.00/0.88 | 0.87/0.61 | 0.83/0.78 | 0.806 | 0/2 | 17/19 | 84.0 | 0.687 | 5.0 | 25.47 |
| `gest_thr=0.60` | 10 | 0.60 | 2 | 2.0 | 1.00/0.88 | 0.70/0.67 | 0.66/0.96 | 0.779 | 0/2 | 13/19 | 12.0 | 0.622 | 5.0 | 25.47 |
| `gest_need=4` | 10 | 0.80 | 4 | 2.0 | 1.00/0.88 | 0.61/1.00 | 0.57/1.00 | 0.727 | 0/2 | 12/19 | 0.0 | 0.825 | 5.0 | 25.47 |
| `gest_cool=0.5` | 10 | 0.80 | 2 | 0.5 | 1.00/0.88 | 0.87/0.43 | 0.83/0.60 | 0.699 | 0/2 | 17/19 | 204.0 | 0.673 | 5.0 | 25.47 |
| `gest_hop=2` | 2 | 0.80 | 2 | 2.0 | 1.00/0.88 | 0.56/0.42 | 0.57/0.87 | 0.690 | 1/2 | 11/19 | 36.0 | 0.727 | 24.8 | 26.74 |
| `gest_need=1` | 10 | 0.80 | 1 | 2.0 | 1.00/0.88 | 0.52/0.40 | 0.57/0.87 | 0.690 | 0/2 | 11/19 | 24.0 | 0.658 | 5.0 | 25.47 |

### Phase-Robustness Check (5 Grid Offsets per Candidate, Day 1 Only)

| Setting | F1 Mean | F1 Min–Max | Action Recall Mean | Urgent Mean | `fw/h` Mean |
|---|---:|---:|---:|---:|---:|
| `baseline` (`hop=10, thr=0.80`) | 0.816 | 0.767–0.871 | 0.726 | 0.40/2 | 12.0 |
| `gest_hop=15` | 0.820 | 0.759–0.909 | 0.726 | 0.80/2 | 14.4 |
| **`gest_thr=0.85`** | **0.829** | 0.767–0.875 | **0.737** | 0.40/2 | 7.2 |
| `gest_cool=2.5` | 0.823 | 0.767–0.871 | 0.725 | 0.80/2 | 9.6 |
| **`gest_need=3`** | **0.833** | **0.814–0.889** | 0.714 | **1.00/2** | **0.0** |

### Recommended Operating Point

- **Primary single-parameter candidate to test next:** **`gest_thr=0.85`** (no firmware change needed; via `SET gest_thr=0.85`).
  - Improves Day 1 Action F1 from `0.826` → **`0.875`** (`+0.049`), action recall `0.74` → **`0.80`**, precision `0.93` → **`0.97`**, visitor wake-ups `15/19` → **`16/19`**, eliminates false wake-ups (`12.0` → **`0.0 /h`**), adds only `+16 ms` average delay (`0.653` → `0.669 s`), keeps compute unchanged (`5.0` gest/s, `25.47%` CPU), and improves mean F1 across all 5 grid phases (`0.816` → `0.829`).
- **Caveat on `gest_hop=15`:** Although it ranks #1 at the default phase (`F1 = 0.909`, `urgent = 1/2`, `visitor = 17/19`, CPU `25.37%`), the phase-robustness check reveals strong phase sensitivity (`F1 0.759–0.909`, mean `0.820`, mean `fw/h = 14.4`), so its single-phase gain should **not** be trusted without unseen-day validation.
- **Alternative precision/urgent-focused candidate:** **`gest_need=3`** (`0.0 fw/h` on every phase, highest mean F1 `0.833`, highest mean `urgent` `1.00/2`, tightest worst-case floor `0.814`), trading slight recall (`0.69` vs `0.74`) and `+86 ms` delay (`0.739 s`).

No firmware was modified or uploaded, Day 2 was not touched, and nothing was pushed to GitHub.

---

## 2026-12-19 — Class-Specific Gesture Confirmation Comparison (Day 1 Only, Cached Twin)

Evaluated per-class consecutive confirmation (`need=3` for `circle` and/or `knock`, `need=2` for all other gestures) while keeping all other baseline settings unchanged (`gest_hop=10`, `gest_thr=0.80`, `gest_cool=2.0`, default word/door settings). Baseline `Detector` logic in `doorbell_twin.py` was preserved untouched. Appended the 3 new candidates to `day1_tuning.csv`.

### Default Phase (`offset=0`) Comparison

| Candidate | Gest R/P | Act R/P | **Act F1** | Urgent | False Urgent | Visitor | `fw/h` | Avg Delay (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 0.78 / 0.78 | 0.74 / 0.93 | 0.826 | 0/2 | 0 | 15/19 | 12.0 | 0.653 |
| `gest_thr=0.85` | 0.83 / 0.86 | 0.80 / 0.97 | 0.875 | 0/2 | 0 | 16/19 | **0.0** | 0.669 |
| **`circle_need=3`** | **0.87 / 0.91** | **0.86 / 0.94** | **0.896** | **1/2** | **0** | **17/19** | 24.0 | 0.667 |
| `knock_need=3` | 0.65 / 0.79 | 0.57 / 0.95 | 0.714 | 0/2 | 0 | 12/19 | **0.0** | 0.616 |
| `circle+knock_need=3` | 0.74 / 1.00 | 0.69 / 1.00 | 0.814 | 1/2 | 0 | 14/19 | **0.0** | 0.639 |
| `gest_need=3` | 0.74 / 1.00 | 0.69 / 1.00 | 0.814 | 1/2 | 0 | 14/19 | **0.0** | 0.739 |

### 5-Phase Robustness Comparison (`offsets = 0, 2, 4, 6, 8`, Day 1 Only)

| Candidate | **F1 Mean** | F1 Min–Max | Act R Mean | Act P Mean | Urgent Mean | False Urgent Mean | Visitor Mean | `fw/h` Mean | Avg Delay Mean (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 0.816 | 0.767–0.871 | 0.726 | 0.934 | 0.40/2 | 0.00 | 14.40/19 | 12.0 | 0.648 |
| `gest_thr=0.85` | 0.829 | 0.767–0.875 | 0.737 | 0.948 | 0.40/2 | 0.00 | 14.60/19 | 7.2 | 0.666 |
| **`circle_need=3`** | **0.886** | **0.844–0.926** | **0.823** | 0.961 | **1.00/2** | **0.00** | **16.20/19** | 14.4 | **0.640** |
| `knock_need=3` | 0.748 | 0.701–0.793 | 0.611 | 0.963 | 0.40/2 | 0.00 | 12.40/19 | 2.4 | 0.650 |
| `circle+knock_need=3` | 0.826 | 0.779–0.889 | 0.709 | 0.992 | 1.00/2 | 0.00 | 14.20/19 | 2.4 | 0.638 |
| `gest_need=3` | 0.833 | 0.814–0.889 | 0.714 | **1.000** | 1.00/2 | 0.00 | 14.40/19 | **0.0** | 0.777 |

### Decision & Trade-off Analysis

- **Recommended final operating point:** **`circle_need=3`** (`need=3` for `circle`, `need=2` for all other gestures; all other baseline settings unchanged).
  - **Clearly outperforms `gest_thr=0.85`** on every recall, urgent, and robustness metric:
    - Mean Action F1: **`0.886`** vs `0.829` (`+0.057`) and baseline `0.816` (`+0.070`).
    - Worst-case phase floor (`0.844`) exceeds the **mean** F1 of every other candidate.
    - Mean Urgent recall: **`1.00/2`** vs `0.40/2` (`gest_thr=0.85` and baseline), with **`0.00` false urgent alerts**.
    - Mean Visitor recall: **`16.20/19`** vs `14.60/19` (`gest_thr=0.85`) and `14.40/19` (baseline).
    - Mean Action delay: **`0.640 s`** — *faster* than both `gest_thr=0.85` (`0.666 s`) and baseline (`0.648 s`), with zero extra compute (`5.0` gest/s, `25.47%` CPU).
  - **Why `knock_need=3` hurts:** True `knock` gestures are shorter and more fragile; requiring 3 consecutive runs kills real visitor wake-ups (`F1_mean = 0.748`, `visitor = 12.40/19`).
  - **Known trade-off:** `circle_need=3` leaves `fw/h` at `24.0` (offset 0) / `14.4` mean vs `0.0` / `7.2` for `gest_thr=0.85` (`0.0` for uniform `gest_need=3`). Validate generalization on Day 2 before finalizing deployment.

No firmware was modified or uploaded, no hardware run was started, Day 2 was not touched, and nothing was pushed to GitHub.

---

## 2026-12-19 — Frozen `circle_need=3` Firmware Verification & Day 1 Final Hardware Evaluation (`run_02_final.json`)

### Firmware & `INFO` Verification (`COM10`)

After uploading the updated firmware (`door_logic.h` + `doorbell_system.ino`), verified over `COM10`:
- `word_model=ptq8`, `int8`, `8-bit`, `43,416 B` | `gesture_model=ptq8`, `int8`, `8-bit`, `41,048 B`
- `espnn=yes`, `cpu_mhz=240`, default `circle_need=0` in both `INFO` and `GET`
- `SET circle_need=3` returned `OK ... circle_need=3 ...` and persisted in `GET` and `INFO`
- Offline regression tests (`test_circle_need.py`): **7/7 passed**
- Simultaneous placement confirmed in `run_02_final.json`: both models `sram` + `simd`, `sram_free = 209,712 B`, `sram_largest = 151,540 B`, `psram_free = 8,115,756 B`
- Settings recorded in `run_02_final.json`: `word_hop=10 word_thr=0.800 word_need=2 word_cool=1.00 gest_hop=10 gest_thr=0.800 gest_need=2 circle_need=3 gest_cool=2.00 awake=6.00`

### Hardware Baseline vs Final Comparison (Day 1, 300 s, Real-Time `speed=1.0`, `COM10`)

| Metric | Baseline (`run_02_baseline_020109.json`, `circle_need=0`) | Final (`run_02_final.json`, `circle_need=3`) | Delta |
|---|---:|---:|---:|
| Valid / `bad_crc` / `bad_len` / `missing` | Yes / `0 / 0 / 0` | Yes / `0 / 0 / 0` | — |
| Audio / Motion samples | `4,800,000` / `15,000` | `4,800,000` / `15,000` | `0` |
| `frames_ok` / `bytes_in` / `bytes_out` | `30,001` / `10,170,013` / `1,640` | `30,001` / `10,170,013` / `1,693` | `+53 B` out |
| Laptop `late_max_s` / dropped / resyncs | `0.079` / `0` / `0` | `0.0` / `0` / `0` | — |
| Word Recall / Precision | `1.00` (`15/15`) / `0.88` | `1.00` (`15/15`) / `0.88` | `0.00 / 0.00` |
| Word Avg Delay | `0.533 s` | `0.533 s` | `0.000 s` |
| Gesture Recall / Precision | `0.78` (`18/23`) / `0.78` | **`0.87` (`20/23`) / `0.91`** | **`+0.09 / +0.13`** |
| Gesture Avg Delay | `0.756 s` | **`0.717 s`** | **`-0.039 s`** |
| **Action Recall / Precision** | `0.74` (`26/35`) / `0.93` | **`0.86` (`30/35`) / `0.94`** | **`+0.12 / +0.01`** |
| **Action F1** | `0.826` | **`0.896`** | **`+0.070`** |
| Action Missed / Wrong-Extra | `9` / `2` | **`5`** / `2` | **`-4` missed** |
| Action Avg Delay | `0.653 s` | `0.667 s` | `+0.014 s` |
| **Urgent** | `0/2` correct, `0` false | **`1/2` correct, `0` false** | **`+1`** |
| **Visitor** | `15/19` correct, `1` false | **`17/19` correct, `2` false** | **`+2` correct, `+1` false** |
| Message | `4/6` correct, `1` false | **`5/6` correct, `0` false** | **`+1` correct, `-1` false** |
| Ring | `3/4` correct, `0` false | `3/4` correct, `0` false | `0` |
| Cancel | `4/4` correct, `0` false | `4/4` correct, `0` false | `0` |
| False wake-ups / hour | `12.0` | `24.0` | `+12.0` |
| MFCC total (`avg` / `max` µs) | `26,641.0 ms` (`1,776` / `4,692`) | `26,634.0 ms` (`1,775` / `1,957`) | `0.00%` |
| Word model total (`avg` / `max` µs) | `1,032.8 ms` (`690` / `844`) | `1,030.8 ms` (`689` / `758`) | `0.00%` |
| Gesture model total (`avg` / `max` µs) | `948.6 ms` (`636` / `1,170`) | `948.3 ms` (`636` / `653`) | `0.00%` |
| Detection + rules total (`max` µs) | `4.1 ms` (`7`) | `4.2 ms` (`6`) | `+0.1 ms` |
| Send total | `2.1 ms` | `2.1 ms` | `0.0 ms` |
| Framing, CRC, buffers | `47,793.1 ms` (`15.93%`) | `47,781.9 ms` (`15.93%`) | `0.00%` |
| **TOTAL busy (CPU util)** | **`76,421.6 ms` (`25.47%`)** | **`76,401.3 ms` (`25.47%`)** | **`0.00%`** |

Bit-exact match with the Day 1 digital twin (`circle_need=3`): `word 1.00/0.88`, `gesture 0.87/0.91`, `ACTIONS 0.86/0.94`, `F1 = 0.896`, `urgent 1/2`, `visitor 17/19`, `message 5/6`, `ring 3/4`, `cancel 4/4`, `fw/h 24.0`, `delay 0.667 s`.

Day 2 has not been run yet; configuration remains frozen (`FINAL_CONFIG.json`). Nothing pushed to GitHub.

---

## 2026-12-19 — Assignment 1 Integration, Hub Reply Improvements & Held-Out Day 2 Evaluation

### Part A — Assignment 1 Battery Server & Hub Integration

- Started existing Assignment 1 FastAPI server (`edge_ai_assignment1`, `app.main:app`, Team 02, unmodified) on `127.0.0.1:8001` (system Python `3.14.0`, `fastapi 0.111.0`, `uvicorn 0.29.0`, `torch 2.12.1+cpu`):
  - `GET /health`: `{'status': 'ok', 'team': 2, 'params': 1281, 'val_mae': 3.978280755236179}`
  - `POST /predict` sample reading: `days_left = 66.94`
- Started project hub (`hub.app:app`) on `127.0.0.1:8000` with `A1_URL=http://127.0.0.1:8001`, `A1_MOCK=0`, `HUB_LM=none`, and no `A1_DIR` override.
- `GET http://127.0.0.1:8000/health` confirmed `a1 = http://127.0.0.1:8001` (real Assignment 1 server).

### Part B — Owner Reply & DND Improvements

- Updated `hub/reply.py` with deterministic, factually grounded templates for `visitor`, `ring`, `message`, `cancel`, `urgent`, `dnd_on`, `dnd_off`, `held_ring`, and `held_message`:
  - Distinct replies for held ring vs held message.
  - Includes exact visitor count (singular/plural) and estimated battery days (`Charge soon.` when `< 14` days; `Battery estimate unavailable.` when `None`).
  - Avoids claiming an `urgent` gesture proves a real emergency (`"Urgent gesture detected (not verified as an emergency); please check the door."`).
- Updated `hub/app.py` to emit `key = f"held_{act}"` when `ring` or `message` arrives while DND is ON, keeping `notified = False` for `held_ring`, `held_message`, `dnd_on`, and `dnd_off`, and `notified = True` for `urgent` even during DND.
- Ran `test_hub.py`: all template unit tests, live Assignment 1 checks, and live DND sequence tests passed. Saved separately in `hub_integration_test.json`.

### Part C — Day 2 Digital Twin & Hardware Evaluations (Unseen, No Tuning)

Generated `scene_02_day2.npz` and `scene_02_day2_truth.json` for the first time. Executed frozen notebook cell 19 (`circle_need=0` and `circle_need=3`). Both 300-second Day 2 hardware runs (`COM10`, `speed=1.0`, PTQ8, SRAM+SIMD, connected to real hub at `http://127.0.0.1:8000`) passed as `VALID` and matched their digital twins **bit-for-bit**.

### Complete Comparison: Day 1 & Day 2 Hardware Runs (300 s, Real-Time, PTQ8, SRAM+SIMD)

| Metric | Day 1 Baseline (`run_02_baseline_020109.json`, `cn=0`) | Day 1 Final (`run_02_final.json`, `cn=3`) | Day 2 Baseline (`run_02_day2_baseline.json`, `cn=0`) | Day 2 Final (`run_02_day2_final.json`, `cn=3`) |
|---|---:|---:|---:|---:|
| Valid / `bad_crc` / `bad_len` / `missing` | Yes / `0/0/0` | Yes / `0/0/0` | Yes / `0/0/0` | Yes / `0/0/0` |
| Audio / Motion samples | `4,800,000` / `15,000` | `4,800,000` / `15,000` | `4,800,000` / `15,000` | `4,800,000` / `15,000` |
| `bytes_in` / `bytes_out` | `10,170,013` / `1,640` | `10,170,013` / `1,693` | `10,170,013` / `2,265` | `10,170,013` / `2,338` |
| `sram_free` / `sram_largest` / `psram_free` (B) | `209,992` / `151,540` / `8,115,756` | `209,712` / `151,540` / `8,115,756` | `209,712` / `151,540` / `8,115,756` | `209,712` / `151,540` / `8,115,756` |
| Word R / P (delay) | `1.00 (15/15)` / `0.88` (`0.533 s`) | `1.00 (15/15)` / `0.88` (`0.533 s`) | `0.86 (12/14)` / `0.86` (`0.554 s`) | `0.86 (12/14)` / `0.86` (`0.554 s`) |
| Gesture R / P (delay) | `0.78 (18/23)` / `0.78` (`0.756 s`) | **`0.87 (20/23)` / `0.91` (`0.717 s`)** | `0.84 (27/32)` / `0.66` (`0.534 s`) | **`0.94 (30/32)` / `0.75` (`0.574 s`)** |
| **Action R / P** | `0.74 (26/35)` / `0.93` | **`0.86 (30/35)` / `0.94`** | `0.80 (36/45)` / `0.92` | **`0.91 (41/45)` / `0.93`** |
| **Action F1** | `0.826` | **`0.896` (`+0.070`)** | `0.857` | **`0.921` (`+0.064`)** |
| Action Missed / Extra | `9` / `2` | **`5`** / `2` | `9` / `3` | **`4`** / `3` |
| Action Avg Delay | `0.653 s` | `0.667 s` | `0.529 s` | `0.568 s` |
| **Urgent** | `0/2` (`0` false) | **`1/2` (`0` false)** | `2/3` (`0` false) | **`3/3` (`0` false)** |
| **Visitor** | `15/19` (`1` false) | **`17/19` (`2` false)** | `20/22` (`2` false) | **`22/22` (`2` false)** |
| Message | `4/6` (`1` false) | **`5/6` (`0` false)** | `7/8` (`0` false) | `7/8` (`0` false) |
| Ring | `3/4` (`0` false) | `3/4` (`0` false) | `0/2` (`0` false) | **`1/2` (`0` false)** |
| Cancel | `4/4` (`0` false) | `4/4` (`0` false) | `6/6` (`1` false) | `6/6` (`1` false) |
| DND | — | — | `1/4` (`0` false) | **`2/4` (`0` false)** |
| False wake-ups / hour | `12.0` | `24.0` | `24.0` | `24.0` |
| MFCC / Word / Gest (ms) | `26,641.0` / `1,032.8` / `948.6` | `26,634.0` / `1,030.8` / `948.3` | `26,633.1` / `1,030.8` / `943.8` | `26,632.9` / `1,030.8` / `943.8` |
| **TOTAL Busy (CPU %)** | `76,421.6 ms` (`25.47%`) | `76,401.3 ms` (`25.47%`) | `76,583.9 ms` (`25.53%`) | `76,392.6 ms` (`25.46%`) |

### Hub Verification (Day 2 Hardware Runs)

- **Day 2 Baseline (`run_02_day2_baseline.json`)**: `39/39` replies, `0` errors, `battery_source = "A1 server http://127.0.0.1:8001"`, `reply_source = "template"`, `days_left` `6.0 → 4.5` days (start `7.0`), avg `22.1 ms` from board decision (max `45.0 ms`), avg round-trip `22.0 ms`. `1` DND event (`150.0 s` → ON, `notified=False`), `3` held messages (`214.59 s`, `238.20 s`, `285.20 s`, `notified=False`), `35` notified.
- **Day 2 Final (`run_02_day2_final.json`)**: `44/44` replies, `0` errors, `battery_source = "A1 server http://127.0.0.1:8001"`, `reply_source = "template"`, `days_left` `6.0 → 4.5` days (start `7.0`), avg `18.8 ms` from board decision (max `44.8 ms`), avg round-trip `18.6 ms`. `2` DND events (`150.0 s` → ON, `168.2 s` → OFF, `notified=False`), `0` held events, `42` notified.

### Remaining Limitations & Failures

- Word recall on Day 2 is `0.86` (`12/14`, 2 missed, 2 false).
- `dnd` gesture recall on Day 2 is `2/4` (`tilt` still missed twice).
- `ring` is `1/2` on Day 2 and `3/4` on Day 1.
- `urgent` is `1/2` on Day 1 (perfect `3/3` on Day 2).
- `false_wakes_per_hour` is `24.0` on both Day 1 Final and Day 2 (2 false visitors per 300 s scene).

Configuration remains frozen (`FINAL_CONFIG.json`). No models were retrained, no tuning was done on Day 2, and nothing was pushed to GitHub.






