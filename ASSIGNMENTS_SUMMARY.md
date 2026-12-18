# Edge AI (AI255TBD) — Complete Assignments Summary (Team 02: Edge Experts)

**Team 02:** Ajay Balaji Srinivas · Anika U Bhat · Atul Roshan Naik · Sahasra Vankadara  
**Hardware (Modules 2–4):** ESP32-S3-DevKitC-1 N16R8 (240 MHz, 16 MB Flash, 8 MB OPI PSRAM)  
**Repository:** `C:\Users\Atul RN\Downloads\Edge_AI`

---

## Overview Across All Assignments

| Module | Directory | Focus | Key Outcome |
|---|---|---|---|
| **Assignment 1** | `edge_ai_assignment1/` | Battery-life prediction MLP & FastAPI serving | `5→32→32→1` MLP (`1,281` params); **3.9784 days** HTTP holdout MAE; **15/15** tests passing |
| **Assignment 2** | `edge_ai_assignment2/` | Audio streaming, LittleFS persistence, Radix-2 FFT, loss accounting & domain shift | `16 kHz int16` on `COM5` (`921600`); **1,711 µs** FFT (`1,084.6×` speedup); **7,056** clean frames; **33/33** tests passing |
| **Assignments 3 & 4** | `edge_ai_assignment3_4/` | Gesture MLP quantisation (PTQ/QAT), ESP-NN kernels, memory placement & repeatability | **PTQ8 + SRAM + SIMD**: **90.00%** accuracy, **636.7 µs** latency, **120/120** laptop–board C agreement across all 4 models |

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
