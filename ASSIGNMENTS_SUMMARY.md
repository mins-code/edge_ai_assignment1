# Edge AI (AI255TBD) — Complete Project & Assignments Context (Team 02: Edge Experts)

**Team 02:** Ajay Balaji Srinivas · Anika U Bhat · Atul Roshan Naik · Sahasra Vankadara  
**Hardware (Modules 2–4 & Course Project):** ESP32-S3-DevKitC-1 N16R8 (240 MHz, 16 MB Flash, 8 MB OPI PSRAM, ESP-NN enabled)  
**Ports:** `COM5` (USB-Enhanced-SERIAL CH343 UART, 921,600 baud) · `COM10` (Native USB CDC)  
**Workspace Root:** `C:\Users\Atul RN\Downloads\Edge_AI`  
**Last Updated:** 19 December 2026 (Course Project complete and ready for review; nothing pushed to GitHub yet)

---

## Overview Across All Assignments & Course Project

| Module | Directory | Focus | Key Outcome |
|---|---|---|---|
| **Assignment 1** | `edge_ai_assignment1/` | Battery-life prediction MLP & FastAPI serving | `5→32→32→1` MLP (`1,281` params); **3.9784 days** HTTP holdout MAE; **15/15** tests passing |
| **Assignment 2** | `edge_ai_assignment2/` | Audio streaming, LittleFS persistence, Radix-2 FFT, loss accounting & domain shift | `16 kHz int16` on `COM5` (`921600`); **1,711 µs** FFT (`1,084.6×` speedup); **7,056** clean frames; **33/33** tests passing |
| **Assignments 3 & 4** | `edge_ai_assignment3_4/` | Gesture MLP quantisation (PTQ/QAT), ESP-NN kernels, memory placement & repeatability | **PTQ8 + SRAM + SIMD**: **90.00%** accuracy, **636.7 µs** latency, **120/120** laptop–board C agreement across all 4 models |
| **Course Project** | `edge_ai_project/` | Complete Smart Doorbell integrating A1–A4 on one ESP32-S3 + local hub | Both **PTQ8** models in **SRAM + SIMD**, frozen **`circle_need=3`**; Day 1 F1 `0.826 → 0.896`, unseen Day 2 F1 **`0.857 → 0.921`**, `3/3` urgent, `22/22` visitor, `0` CRC errors, `25.46%` busy, `~57.28 J`/day datasheet est., 8-page PDF report ready |

### Python Environments Used

| Environment | Path / Version | Key Packages | Used For |
|---|---|---|---|
| **Assignment 3/4 venv** | `edge_ai_assignment3_4\.venv` (Python `3.11.9`) | `numpy 2.4.6`, `torch 2.15.0+cpu`, `matplotlib 3.11.2`, `nbformat 5.11.1`, `nbclient 0.11.0`, `ipykernel 7.4.0` | Executing `project_models.ipynb` and `doorbell_gesture.ipynb` |
| **System Python** | `python` (Python `3.14.0`) | `fastapi 0.111.0`, `uvicorn 0.29.0`, `requests 2.32.5`, `torch 2.12.1+cpu`, `pydantic 2.12.5`, `fitz` (PyMuPDF `1.26.7`) | `export_model.py` (uses Python 3.12+ nested quotes in f-string on line 95), Assignment 1 server (`:8001`), hub (`:8000`), `play_scene.py`, `build_analysis.py`, `build_report.py`, regression tests |

---

## Assignment 1: Battery Life Prediction API (`edge_ai_assignment1/`)

### Scope & Implementation
- **Dataset & Cleaning:** `2,000` raw telemetry rows cleaned to **`1,976`** valid readings (`1,581` development, `395` held-out test with seed `0`), removing zero-voltage, `−127 °C`, and zero-RSSI faults.
- **Model Selection:** Compared linear regression (`19.7314` days holdout MAE) against normalized MLPs across 3-fold CV. Selected a **`5 → 32 → 32 → 1`** ReLU network (`1,281` parameters; `5,124 B` float32 / `1,281 B` int8; `1,216` MACs) trained with Smooth L1 loss (`320` epochs, Adam, lr `0.003`).
- **Serving:** FastAPI + Uvicorn (`app/main.py`) with Pydantic input validation (HTTP 422 on invalid sensor ranges), single (`POST /predict`) and batch (`POST /predict_batch`) routes, and `/health` + `/model_info` introspection.

### Verified Results
- **Accuracy:** **3.9784 days** MAE on 395 held-out Team 02 readings sent over HTTP (`3.9783` full precision vs `2.8810` train MAE).
- **Local Verification:** `python -m unittest discover -s tests -v` → **15 passed, 0 failed, 0 skipped**.
- **Latency Benchmarks:**
  - Loopback (macOS arm64): **0.845 ms** keep-alive p50 (`0.045 ms` inference); **2.80 ms** for 400-row batch vs `346.57 ms` sequential (**124×** speedup).
  - Public Codespaces endpoint: keep-alive round-trip p50 **84.686 ms** (`0.297 ms` inference) vs no-keepalive p50 **1,436.189 ms** (`0.279 ms` inference).

### Key Deliverables
- `app/` (`main.py`, `model.py`, `artifacts.py`, `sensors.py`), `client/bench.py`, `model/` (`model.pt`, `config.json`), `tests/test_service.py`, `reports/REPORT.md`, `HANDOFF.md`.

---

## Assignment 2: The Doorbell's Ears (`edge_ai_assignment2/`)

### Mission 1 — The Pipe (Transport & Overhead)
- Benchmarked UART (`COM5`) and Native USB CDC (`COM10`) with 13 B/frame header + CRC32 framing (`mission1_pipe.py`).
- **Selected Link:** `COM5` at `921,600` baud, `samples_per_packet=320` (20 ms frames, `1.99%` overhead): measured **`89,611 B/s`** payload / **`91,432 B/s`** wire (**2.80×** real-time margin for `16 kHz int16` at `32,650 B/s` wire).
- Unpaced `speed=0` on `COM10` overflowed the board RX buffer (`100` `bad_crc`, `145` `seq_gaps` at `spp=320`).

### Mission 2 — Sampling, Quantisation & Persistent Storage
- **Aliasing Verification:** Silence clip `120` showed a `6,282.0 Hz` tone at 48 kHz folding to **`1,718.0 Hz`** at 8 kHz with `antialias=False`, suppressed by `team_audio.py`'s 255-tap windowed-sinc LPF (`antialias=True`).
- **Selected Format:** `16,000 Hz`, `int16`, `scale=1.0`, `antialias=True` — **76.94 dB** (word) / **70.68 dB** (silence) SQNR, `0` clipped samples (`4,608,000 B` for 144 clips).
- **Memory & Flash Persistence:** Measured contiguous capacities of **`7.168 s`** (SRAM) and **`256 s`** (OPI PSRAM). Added `cmdSave()` (`LittleFS`) and custom `partitions.csv` (`9.875 MiB` / `10,354,688 B` LittleFS); verified byte-for-byte `DUMP` (`CRC 0x4c3c7945`) after disconnecting both USB-C cables.

### Mission 3 — Real-Time Feature Extraction & FFT Optimization
- **Baseline DFT:** Benchmarked original $O(N^2)$ `dft()` (commit `176dbd6`) for 10 s at `speed=1.0` on both `COM5` (`1,855,697.5 µs` median) and `COM10` (`1,855,696.0 µs` median); both timed out at `~30.1 s` with `16/499` frames (`483` lost).
- **Radix-2 FFT (`features.h`):** In-place Cooley-Tukey FFT with precomputed twiddle/bitrev tables achieved **`1,711 µs`** median (`1,084.6×` speedup, `8.6%` of 20 ms hop; **`1,734 µs`** for MFCC-13) and **`0.000286 dB`** max error across all `7,199` continuous frames.
- **Bottleneck:** Speed sweeps (`2.756×` `feat=False` vs `2.753×` `feat=True` on `COM5`) proved UART bandwidth (`92,160 B/s`), not compute, is the bottleneck.

### Mission 4 — Loss Accounting & Dataset Construction
- **Clean 144-Clip Dataset:** `7,200` packets, `2,304,000` samples, `7,199` continuous frames, `0` errors; excluded `143` boundary-crossing frames → **`X.shape = (144, 49, 40)`** `float32` (`7,056` clean frames; `24` clips / `1,176` frames per class).
- **Fail-Closed Loss Handling:** Unified `build_and_validate_datasets()` and `rebuild_datasets_with_metadata()` via `_shared_dataset_workflow()`; enforced universal integrity checks and host-side `orig_map` timeline reconstruction for deliberate-skip streams (`skip=(10,11,200)` and `skip=(10,49,150)`).
- **Fastest Zero-Loss (`feat=False`):** `COM5` **2.737×** effective (req `32×`, `89,360.5 B/s` wire); `COM10` **5.713×** effective (req `6×`, `186,536.0 B/s` wire).
- **Offline Regression Suite:** `python -m pytest test_mission4_loss_handling.py -q` → **33 passed in 9.72 s**.

### Mission 5 — Domain Shift & Nearest-Centroid Classification
- **Discrepancy Separation:** Board-vs-NumPy on identical `int16` inputs = **`0.000286 dB`** max (within `0.05 dB` limit); original `float32`-vs-board = **`0.246574 dB`** max (quantisation-driven).
- **Classifier (80-D `(mean, std)`, `96` train / `48` test):**
  - `16 kHz int16 S=1.0`: **79.17%** (`Laptop → Laptop` and `Laptop → Board`, `0.00%` drop).
  - Preprocessing-induced shifts: `int8 S=1.0` → **54.17%** (`2.99 dB` RMSE); `int8 S=0.25` → **50.00%** (`3.37 dB` RMSE); `8 kHz no-AA` → **16.67%** (`11.16 dB` RMSE).

### Key Deliverables
- `team_02_module2_report.pdf` (17 pages), `doorbell_board_starter/` (`.ino`, `features.h`, `partitions.csv`), `mission1–5` scripts, `test_mission4_loss_handling.py`, `results/` (CSVs, PNGs, NPZs, `data_card.md`).

---

## Assignments 3 & 4: The Doorbell That Reads Your Hand (`edge_ai_assignment3_4/`)

### Model, Quantisation & Firmware
- **Task & Architecture:** `6`-class IMU gesture classification (`idle, wave, circle, shake, knock, tilt`) on `100 × 6 int16` 50 Hz windows (`600` train / `120` test, Team `2`). MLP `600 → 64 → 32 → 6` (`40,742` parameters; `162,968 B` float32 / `41,048 B` int8 weights+biases).
- **Quantisation (Tasks 3–5):**
  - PTQ: `8`-bit **90.00%** (`108/120`), `6/4/3`-bit **90.83%** (`109/120`), collapsing at `2`-bit to **37.50%** (`45/120`).
  - QAT (STE `x + (q - x).detach()`): `2`-bit recovered to **84.17%** (`101/120`, `+46.67 pp`).
- **Firmware Fix:** Added `Serial.setRxBufferSize(4096)` before `Serial.begin(921600)` in `doorbell_gesture/doorbell_gesture.ino` to receive 1,213-byte binary frames reliably over `COM10` Native USB.

### Hardware Verification & Repeatability (Tasks 6–9)
- **Laptop–Board Parity:** All 4 exported models (`float`, `ptq8`, `ptq2`, `qat2`) achieved **120/120** laptop–board prediction agreement with the plain-C kernel.
- **Placement & Kernel Benchmarks (Warm / Cold µs):**
  - **Float (C only):** Flash `6465.2 / 6465.3`, SRAM `2241.6 / 2243.7`, PSRAM `3971.0 / 3971.5`.
  - **PTQ8 (SRAM):** C `3269.6 / 3272.6`, ANSI `2245.9 / 2248.0`, SIMD **`636.7 / 639.0`** (**5.14×** over C; **3.52×** over best float; `120/120` agreement across C, ANSI, SIMD).
  - **PTQ2 & QAT2 (SRAM SIMD):** `636.7 / 639.0 µs` and `636.8 / 639.0 µs` (no latency/storage advantage since 2-bit weights are stored as `int8`; ANSI/SIMD agreed with C on `114/120` for PTQ2 and `116/120` for QAT2).
- **Repeatability:** Two independent benchmark runs per model (`benchmark_repeat/*_run{1,2}.json`, `120` total configurations): `results_*.json == run1`, **`0/120`** prediction differences between `run1` and `run2`, and `<= 0.2 µs` max mean latency change.
- **Selected Deployment:** **PTQ8 + SRAM + SIMD** (`90.00%` accuracy, `636.7 µs` warm latency, `41,048 B` weights+biases, `74.81%` storage reduction vs float; final `doorbell_gesture/model.h` exported from `model_ptq8.npz`).

### Key Deliverables
- `doorbell_gesture.ipynb` (completed with saved outputs for Tasks 1–9), `model_{float,ptq8,ptq2,qat2}.npz`, `results_{demo,float,ptq8,ptq2,qat2}.json`, `benchmark_repeat/*.json` (8 files), `gestures.png`, `ptq_vs_qat.png`, `placement.png`, `verdict.png`, `doorbell_gesture/{doorbell_gesture.ino, mlp.h, model.h}`, `EXPERIMENT_LOG.md`, `requirements.txt`.

---

## Course Project: The Complete Smart Doorbell (`edge_ai_project/`)

### How All Four Assignments Connect
- **Front door (Laptop, `play_scene.py`):** Replays Team 02's 300-second compressed day at `1.0×` real time (`20 ms` ticks: `320` int16 audio samples at `16 kHz` + `1` six-axis int16 IMU sample at `50 Hz`) over native USB CDC (`COM10`), framed as `A5 5A | type | seq u32 | len u16 | payload | crc32`.
- **Doorbell (ESP32-S3, `doorbell_system/`):** Runs Assignment 2 MFCC-13 (`features.h`), Assignment 3 word PTQ8 model (`word_model.h`), and Assignment 4 gesture PTQ8 model (`gesture_model.h`) simultaneously in internal **SRAM** with **ESP-NN SIMD** kernels (`mlp.h`), plus continuous-stream confirmation (`circle_need=3`) and door rules (`door_logic.h`). Only compact `'V'` (detection) and `'C'` (action) frames leave the board — never raw audio or motion.
- **Home hub (Laptop, `hub/` + Assignment 1):** `hub/app.py` (`:8000`, `A1_MOCK=0`, `HUB_LM=none`) tracks daily visitor count and DND state (holds `ring`/`message` while ON, `urgent` always notifies), queries the unmodified Assignment 1 FastAPI server (`:8001`) via `POST /predict`, and writes deterministic, factually grounded replies via `hub/reply.py`.

### Chronological Engineering & Debugging Milestones

1. **Native USB (`COM10`) CRC Corruption Fix (`board_link.py`)**
   - *Symptom:* Starter firmware with demo models suffered `21` bad CRCs / `20` missing frames in 60 s (`run_02_demo.json`), `20 / 20` in retry (`run_02_demo_retry.json`), and `6 / 6` in a 15 s check (`run_02_transport_check.json`). All bytes arrived (`bytes_in == bytes_sent + 13` for the `E` frame); tiny 25 B `M` frames passed while 653 B `A` frames failed at non-deterministic offsets.
   - *Tried without effect:* Increasing `Serial.setRxBufferSize()` from `4096` to `32768`; separating `A` and `M` serial writes; reconnecting board.
   - *Root cause (proven by hardware isolation probes, 10 s / 500 ticks each on `COM10`):* `Board.read_frame()` mutated `self.s.timeout` (`0.1` then restore `old`) twice per poll from the reader thread while the main thread called `b.s.write()`. On Windows `pyserial` + `usbser.sys`, toggling `timeout` triggers port reconfiguration concurrently with in-flight writes (`b2b no-thread`: `0` bad CRCs; `original thread`: `8`; `toggling timeout every 5 ms, no reads`: **`65` bad CRCs**; `in_waiting` only / no timeout mutation: **`0` bad CRCs**). Assignment 2's `board_link.py` never mutated `timeout` inside its reader thread.
   - *Minimal fix:* Removed all `self.s.timeout` mutation from `Board.read_frame()` (now polls `in_waiting`, reads available bytes, or sleeps `5 ms`). Verified zero errors on 15 s (`run_02_fix_verify_15s.json`) and 60 s (`run_02_fix_verify_60s.json`). No firmware re-upload or CRC weakening needed.

2. **Demo Model Domain Shift Observation**
   - On 60 s of verified streaming (`run_02_fix_verify_60s.json`), the instructor's demo models (trained at another door) triggered `57` false `stop` word detections (`word` precision `0.03`), reproducing Assignment 2's domain-shift lesson.

3. **Training, Quantiser Reuse & Header Export (`project_models.ipynb`)**
   - Set `TEAM = 2`, copied the five quantiser functions (`quantise_tensor`, `calibrate`, `quantise`, `int_forward`, `fake_quant`) **verbatim** from `edge_ai_assignment3_4/doorbell_gesture.ipynb`, and passed the cell 4 self-tests (`8-bit agreement with float: 98%`).
   - Trained both models as **PTQ8** (`WORD_METHOD, WORD_BITS = 'ptq', 8`; `GEST_METHOD, GEST_BITS = 'ptq', 8`):
     - **Word (`model_word.npz`):** `637 → 64 → 32 → 6`, `43,110` params, `720` (`144×5`) train / `72` test clips (`49×13` MFCC), classes `on, off, stop, go, _unknown, _silence`; Float **`0.931`** → PTQ8 **`0.931`**; `47,744 B` `.npz`, `187,073 B` `doorbell_system/word_model.h`.
     - **Gesture (`model_gesture.npz`):** `600 → 64 → 32 → 6`, `40,742` params, `600` train / `120` test windows (`100×6` IMU), classes `idle, wave, circle, shake, knock, tilt`; Float **`0.908`** → PTQ8 **`0.917`**; `45,320 B` `.npz`, `174,494 B` `doorbell_system/gesture_model.h`.
   - *Frozen SHA-256 hashes (`FINAL_CONFIG.json`):*
     - `model_word.npz`: `841fcddca9c833c791b6a42ea2fa0478aee6fdcd3c8074b3bebb12f6a6226cf3`
     - `doorbell_system/word_model.h`: `4b9a02fea7cdbee711e11bb6192b269497357ae5782266a305576ff3411fce8a`
     - `model_gesture.npz`: `c088b07d6c53b578655dcff1dd85dd11daeb7aa2fae7cc50afdacbc24cf04176`
     - `doorbell_system/gesture_model.h`: `c56d99d209d13aca13c662b3db38f7b317b256f7f19631d3e1a69e80cd134764`
   - *Note:* `export_model.py` line 95 uses Python 3.12+ nested double-quoted f-string syntax, so it ran on system Python `3.14.0` instead of the venv's `3.11.9`.

4. **Placement/Kernel Benchmarking (`board_check.json`) & CLI Flags (`play_scene.py`)**
   - Timed all 18 warm/cold combinations across `flash`, `sram`, `psram` × `c`, `ansi`, `simd` (`espnn=yes`, `240 MHz`).
   - Selected simultaneous **SRAM + SIMD** (`84,464 B` W+B combined vs `237,556 B` largest free SRAM block pre-place):
     - **Word:** `683.70 µs` warm / `692.51 µs` cold (**6.3×** vs Flash+C `4,312.75 µs`).
     - **Gesture:** `616.73 µs` warm / `622.12 µs` cold (**6.6×** vs Flash+C `4,059.64 µs`).
   - Extended `play_scene.py` with `--word-place`, `--gesture-place`, `--word-kernel`, and `--gesture-kernel`, validating `OK` responses and verifying simultaneous state via `INFO` before `STREAM`.
   - Raised laptop reader idle timeout in `play_scene.py` from `30 s` to `60 s` after the first 300 s baseline attempt (`run_02_baseline.json`) tripped during Day 1's legitimate **29.74 s quiet gap** (`135.894–165.632 s`).

5. **Day 1 Baseline, Tuning & Deliberate Improvement (`circle_need=3`)**
   - Valid 300 s Day 1 hardware baseline (`run_02_baseline_020109.json`) matched the digital twin bit-for-bit (`Action F1 = 0.826`, `urgent 0/2`, `visitor 15/19`).
   - Cached `1,496` word runs + `14,901` gesture runs (`day1_tuning.csv`, `day1_tuning.png`). Raw traces showed short `0.2 s` leading-edge `circle` transients triggering the `2.0 s` cooldown or stealing the awake window before true `wave`/`shake`/`knock` gestures arrived.
   - Five-phase grid-offset robustness check (`offsets 0, 2, 4, 6, 8`) showed `gest_hop=15` (F1 `0.909` at offset 0) was phase-sensitive (`0.759–0.909`, mean `0.820`), while class-specific **`circle_need=3`** dominated:
     - `baseline (circle_need=0)`: off=0 F1 `0.826`, 5-phase mean `0.816` (`0.767–0.871`), urgent mean `0.40/2`, visitor mean `14.40/19`, `fw/h` mean `12.0`, delay `0.648 s`.
     - `gest_thr=0.85`: off=0 F1 `0.875`, 5-phase mean `0.829` (`0.767–0.875`), urgent mean `0.40/2`, visitor mean `14.60/19`, `fw/h` mean `7.2`, delay `0.666 s`.
     - **`circle_need=3` (Frozen)**: off=0 F1 **`0.896`**, 5-phase mean **`0.886` (`0.844–0.926`)**, urgent mean **`1.00/2` (`0` false)**, visitor mean **`16.20/19`**, `fw/h` mean `14.4`, delay **`0.640 s`**.
     - `knock_need=3` hurt badly (mean F1 `0.748`, visitor `12.40/19`); uniform `gest_need=3` gave `0.0 fw/h` and mean F1 `0.833` but higher delay (`0.777 s`) and lower recall (`0.714`).
   - Implemented `circle_need` in `doorbell_system/door_logic.h`, `doorbell_system/doorbell_system.ino` (`SET`/`GET`/`INFO`), and `doorbell_twin.py` (`circle_need=0` preserves baseline). Passed **7/7** regression tests (`test_circle_need.py`). Re-uploaded firmware via Arduino IDE and verified `circle_need` over `COM10`. Frozen in `FINAL_CONFIG.json` (Day 1 only; no tuning on Day 2).

6. **Assignment 1 Integration, Hub Replies & Held-Out Day 2 Evaluation**
   - Started unmodified Assignment 1 FastAPI server on `127.0.0.1:8001` (`Team 2`, `1,281` params, `val_mae 3.9783`, sample `/predict = 66.94 days`) and hub on `127.0.0.1:8000` (`A1_MOCK=0`, `HUB_LM=none`, `A1_DIR` cleared).
   - Improved `hub/reply.py` and `hub/app.py`: deterministic templates for `visitor`, `ring`, `message`, `cancel`, `urgent` (explicitly unverified gesture, not a confirmed emergency), `dnd_on`, `dnd_off`, distinct `held_ring` vs `held_message`, exact visitor count, battery estimate (`Charge soon.` `<14 d`; `Battery estimate unavailable.` if `None`). Passed `test_hub.py` (`hub_integration_test.json`).
   - Generated Day 2 for the first time, executed frozen notebook cell `19`, and ran both 300 s hardware evaluations against the real hub.

### Complete 4-Run Hardware Evaluation (300 s, `COM10`, `1.0×` Real-Time, PTQ8, SRAM + SIMD)

Every hardware run was **VALID** (`0` bad CRCs, `0` bad len, `0` missing frames, `4,800,000` audio / `15,000` IMU samples, `0` dropped/resyncs) and matched its digital twin **bit-for-bit**.

| Metric | Day 1 Baseline (`run_02_baseline_020109.json`) | Day 1 Final (`run_02_final.json`) | Day 2 Baseline (`run_02_day2_baseline.json`) | Day 2 Final (`run_02_day2_final.json`) |
|---|---:|---:|---:|---:|
| `circle_need` | `0` | `3` | `0` | `3` |
| `bytes_in` / `bytes_out` (`V`+`C`) | `10,170,013` / `1,640` | `10,170,013` / `1,693` | `10,170,013` / `2,265` | `10,170,013` / `2,338` |
| `sram_free` / `psram_free` (B) | `209,992` / `8,115,756` | `209,712` / `8,115,756` | `209,712` / `8,115,756` | `209,712` / `8,115,756` |
| Word R / P (delay) | `1.00 (15/15)` / `0.88` (`0.533 s`) | `1.00 (15/15)` / `0.88` (`0.533 s`) | `0.86 (12/14)` / `0.86` (`0.554 s`) | `0.86 (12/14)` / `0.86` (`0.554 s`) |
| Gesture R / P (delay) | `0.78 (18/23)` / `0.78` (`0.756 s`) | **`0.87 (20/23)` / `0.91` (`0.717 s`)** | `0.84 (27/32)` / `0.66` (`0.534 s`) | **`0.94 (30/32)` / `0.75` (`0.574 s`)** |
| **Action R / P** | `0.74 (26/35)` / `0.93` | **`0.86 (30/35)` / `0.94`** | `0.80 (36/45)` / `0.92` | **`0.91 (41/45)` / `0.93`** |
| **Action F1** | `0.826` | **`0.896` (`+0.070`)** | `0.857` | **`0.921` (`+0.064`)** |
| Avg Action Delay | `0.653 s` | `0.667 s` | `0.529 s` | `0.568 s` |
| **Urgent** | `0/2` (`0F`) | **`1/2` (`0F`)** | `2/3` (`0F`) | **`3/3` (`0F`)** |
| **Visitor** | `15/19` (`1F`) | **`17/19` (`2F`)** | `20/22` (`2F`) | **`22/22` (`2F`)** |
| Message / Ring / Cancel | `4/6 (1F)` / `3/4` / `4/4` | **`5/6 (0F)`** / `3/4` / `4/4` | `7/8` / `0/2` / `6/6 (1F)` | `7/8` / **`1/2`** / `6/6 (1F)` |
| DND (`tilt` toggle) | — | — | `1/4` (`0F`) | **`2/4` (`0F`)** |
| False wake-ups / hr | `12.0` | `24.0` | `24.0` | `24.0` |
| Board Busy (`%`) | `25.47%` | `25.47%` | `25.53%` | `25.46%` |
| Hub Replies / Avg Latency | — | — | `39/39`, `0 err`, `22.1 ms` (max `45.0`) | **`44/44`, `0 err`, `18.8 ms` (max `44.8`)** |
| DND / Held Events | — | — | `1` ON (stuck), `3` held msgs, `35` notif | `2` (`150.0 s` ON, `168.2 s` OFF), `0` held, `42` notif |

### Cost Breakdown, Memory, USB Traffic & Datasheet Energy (Day 2 Final)
- **Source-derived SRAM (no double-counting):** MFCC heap `52,452 B` (verified from `features.h`) + `fbuf` `1,920 B`; Word alloc `43,512 B` + `wordWin` `2,548 B` (`+128 B` Flash meta); Gesture alloc `41,144 B` + `gestWin` `2,400 B` (`+72 B` Flash meta); shared `bufA/B` **`2,048 B`** (counted once); `crcTable` `1,024 B` + `buf` `2,061 B` + USB RX `32,768 B` (`35,853 B`). Measured heap drop: `294,680 → 209,712 B` (`Δ = 84,968 B`).
- **Stage CPU shares (`300 s`):** Framing/CRC/buffers `15.93%` (`47,778.0 ms`), MFCC `8.88%` (`26,632.9 ms`, `1,775.6 µs`/run), Word `0.34%` (`1,030.8 ms`, `689.0 µs`/run), Gesture `0.32%` (`943.8 ms`, `633.0 µs`/run), Detection+rules `0.00%` (`4.2 ms`), Send `0.00%` (`3.0 ms`), **Total busy `25.46%` (`76,392.6 ms`)**.
- **USB traffic:** `10,170,013 B` in (`9,600,000 B` audio + `180,000 B` IMU + `390,013 B` framing incl. 13 B `E`); `2,338 B` out (`54` `V`×`27 B` + `44` `C`×`20 B`, **excluding** final `S` summary frame — formatted before `sendFrame('S')` in `doorbell_system.ino` line 187). **`4,106×` reduction** vs raw audio.
- **Energy estimate (ESP32-S3 Datasheet v2.2, Table 5-9, pp. 67–68, 240 MHz, peripheral clocks enabled, 3.3 V):** `P_idle = 0.15708 W` (`47.6 mA`), `P_active = 0.29007 W` (`87.9 mA`), `ΔP = 0.13299 W`. `E_idle = 47.1240 J` + `E_inc = 10.1595 J` = **`57.2835 J` (~`57.28 J`)** *(datasheet reference condition, not measured current; excludes laptop and dev-board overhead)*. Assignment 1 sees `rings_per_day` (`days_left` `7.0 → 6.0 → 4.5` across Day 2) but cannot directly observe compute utilization changes.

### Key Deliverables (`edge_ai_project/`)
- **Report & Analysis:** `team_02_course_project_report.pdf` (8 pages, verified), `build_analysis.py`, `build_report.py`, `cost_breakdown.csv`, `analysis_summary.json`, `day1_tuning.csv`, `day1_tuning.png`, `fig_{system_arch,placement_bench,day_comparison,cost_energy}.png`, `EXPERIMENT_LOG.md`.
- **Models, Notebook & Config:** `project_models.ipynb` (outputs saved for cells `1, 3, 4, 6, 8, 10, 12, 15, 17, 19`), `model_word.npz`, `model_gesture.npz`, `FINAL_CONFIG.json`, `board_check.json`.
- **Firmware & Host Code:** `doorbell_system/{doorbell_system.ino, door_logic.h, features.h, mlp.h, word_model.h, gesture_model.h}`, `board_link.py`, `play_scene.py`, `doorbell_twin.py`, `hub/{app.py, reply.py}`, `run_demo.ps1`.
- **Tests & Run Logs:** `test_circle_need.py` (`7/7` pass), `test_hub.py`, `hub_integration_test.json`, `run_02_baseline_020109.json`, `run_02_final.json`, `run_02_day2_baseline.json`, `run_02_day2_final.json` (plus all preserved earlier diagnostic/demo JSONs).

### Live Demo Commands (Instructor's Unseen Day `<N>`)
```powershell
# Terminal 1 — Assignment 1 Battery Server (port 8001)
cd edge_ai_assignment1; python -m uvicorn app.main:app --host 127.0.0.1 --port 8001

# Terminal 2 — Project Hub (port 8000)
Remove-Item Env:A1_DIR -ErrorAction SilentlyContinue
$env:A1_URL="http://127.0.0.1:8001"; $env:A1_MOCK="0"; $env:HUB_LM="none"
cd edge_ai_project; python -m uvicorn hub.app:app --host 127.0.0.1 --port 8000

# Terminal 3 — Verify health & run unseen day (frozen SRAM+SIMD, circle_need=3)
cd edge_ai_project; .\run_demo.ps1 -Day <N> -Port COM10
```

### Outstanding Items / Pre-Push Notes
- Confirm final individual contribution allocations on Pages 1 & 8 of `team_02_course_project_report.pdf` with all four team members before viva/submission.
- Remaining known model errors: Day 1 `urgent` `1/2` (`229.61 s` `shake → knock`) and `260.45 s` missed `knock → ring`; Day 2 `word` recall `0.86` (`12/14`), `ring` `1/2`, `dnd` `2/4` (`45.08 s` & `73.81 s` `tilt → circle`); `false_wakes_per_hour = 24.0` on Day 1 Final and both Day 2 runs.
- Nothing in `edge_ai_assignment1`, `edge_ai_assignment2`, or `edge_ai_assignment3_4` was modified during the Course Project; nothing has been pushed to GitHub yet.
