# Edge AI Assignments 3 & 4 — Experiment log
**Team:** 02 | **Date:** 4 December 2026 | **Board:** ESP32-S3-DevKitC-1 N16R8
**Status:** Assignment 3 complete: all four models deployed and verified on 120/120 windows with the C kernel. Assignment 4 complete (Tasks 7–9); all four models benchmarked twice. Final report and video pending.

This log consolidates the actual outputs and conversation history recorded so far. Predictions are distinguished from measurements. No unperformed experiment is marked complete.

## Environment and reproducibility

- Windows PowerShell; Python virtual environment `.venv` (`Python 3.11.9`); installed dependencies: `numpy==2.4.6`, `torch==2.15.0`, `matplotlib==3.11.2`, `pyserial==3.5`, `jupyter==1.1.1`, `ipykernel==7.4.0`, `nbformat==5.11.1` (recorded in `requirements.txt`).
- Arduino ESP32-S3 Dev Module; USB CDC On Boot enabled; OPI PSRAM; CPU 240 MHz (verified); serial 921600; COM10 native USB.
- Team seed: 2. Synthetic data: 600 training windows, 120 held-out windows, each 100 × 6 int16, 50 Hz, 2 seconds. Calibration: 300 training windows, RNG seed 0.
- MLP: 600→64→32→6; 40,742 parameters; 60 epochs Adam, lr 0.001, batch 32, dropout 0.3. QAT fine-tuning: 15 epochs, lr 0.0003, seed 1002.
- Preserve the saved model files; do not retrain after hardware measurements without repeating them.

## Hardware setup and troubleshooting

| Issue | Evidence | Resolution | Result |
|---|---|---|---|
| PING timeout on COM5 | CH343 UART bridge; USB CDC enabled in firmware | Switched to native USB COM10 | INFO returned demo model |
| Stream stopped before first prediction | `expected prediction 0, got S 0`; summary: timeout, frames_ok=0, bad_crc=0, bad_len=0, predictions=0 | Added summary printing in board_link.py; increased RX buffer using `Serial.setRxBufferSize(4096)` before `Serial.begin(921600)` in sketch | All demo tests completed |
| Jupyter NameError | quantise_tensor not defined; function cell unexecuted | Removed leftover TODO raise, executed function definition before check | TODO 1 passed |

Likely cause of streaming failure was insufficient RX buffering for a 1,213-byte frame (1,200-byte data, 9-byte header, 4-byte CRC). The buffer change resolved symptoms; overflow was not independently instrumented.

## Demo verification (not assignment model results)

Demo: 41,048 B weights and biases; 2,048 B activation buffers; all kernels 109/120 (90.83%) correct; ANSI and SIMD each agreed with C on 120/120. All 18 benchmarks completed. `results_demo.json` saved.

| Placement | C warm/cold (µs) | ANSI warm/cold (µs) | SIMD warm/cold (µs) |
|---|---:|---:|---:|
| Flash | 3898.8 / 3899.4 | 2866.1 / 2867.4 | 2096.9 / 2111.0 |
| SRAM | 3269.3 / 3272.2 | 2245.8 / 2248.0 | 636.7 / 638.9 |
| PSRAM | 3711.0 / 3714.8 | 2687.1 / 2688.5 | 1264.7 / 1271.2 |

## Assignment 3 — Task 1: Sensor data

Observed: train (600,100,6) int16; test (120,100,6). Plot: gestures.png.
Idle: near constant acceleration, small gyro noise. Wave: smooth periodic oscillations. Circle: phase-shifted multi-axis signals. Shake: fast large oscillations. Knock: separate sharp impacts with rebounds. Tilt: changed gravity projection and transient angular rate. Idle acceleration includes gravity.

## Task 2: Float baseline

40,742 parameters; 162,968 B Float32 weights/biases; 108/120 correct, 90.00%.

## Task 3: Quantiser

- TODO 1: symmetric per-tensor weights with zero point 0, floor(x+0.5), clipping and int8 storage. Maximum reconstruction error 0.001064231193910442 vs scale/2 0.0010642656895119373; 2-bit values [-1,0,1]. PASS.
- TODO 2: training-only calibration and int32 biases in units of input scale × weight scale. PASS.

| Layer | Matrix shape | Activation max (rounded) | Weight scale | Input scale |
|---|---|---:|---:|---:|
| 0 | (64,600) | 8.72 | 0.00213 | 0.06868 |
| 1 | (32,64) | 24.73 | 0.00350 | 0.19476 |
| 2 | (6,32) | 30.84 | 0.00460 | 0.24283 |

- TODO 3: cast operands to int32 before MAC, float32 scaling and floor(x+0.5) to match plain C firmware, ReLU/clamp 0..127, final dequantisation. Float accuracy 0.900, PTQ8 0.900, 120/120 prediction agreement. PASS.

## Task 4: PTQ

Pre-experiment LLM predictions recorded in conversation before the precision sweep (8-bit already known). Accuracy expected to deteriorate at low precision.

| Bits | Predicted accuracy | Observed PTQ | Correct/120 |
|---|---|---:|---:|
| 8 | 90% (known) | 90.00% | 108 |
| 6 | 85–90% | 90.83% | 109 |
| 4 | 75–90% | 90.83% | 109 |
| 3 | 55–80% | 90.83% | 109 |
| 2 | 25–60% | 37.50% | 45 |

Prediction underestimated robustness at 3/4 bits (and slightly at 6). PTQ collapsed at 2 bits; one extra correct answer at 3–6 bits does not establish improved generalisation.

## Task 5: QAT

Pre-experiment prediction: QAT will improve 2-bit accuracy substantially, with marginal changes at higher precisions; complete recovery not guaranteed.
TODO 4 fake_quant: quantise/dequantise in forward pass, STE x+(q-x).detach() passes identity gradient in backward pass.

| Bits | PTQ | QAT | QAT correct/120 |
|---|---:|---:|---:|
| 8 | 90.00% | 90.83% | 109 |
| 6 | 90.83% | 90.83% | 109 |
| 4 | 90.83% | 90.83% | 109 |
| 3 | 90.83% | 90.83% | 109 |
| 2 | 37.50% | 84.17% | 101 |

2-bit QAT improved by 46.67 percentage points and restored 56 of 63 lost correct classifications (88.89%). Remaining gap to float: 5.83 pp. Plot: ptq_vs_qat.png.

## Task 6: Export and deployment

All four NPZ files saved on 4 Dec 2026. Float file 165,446 B; PTQ8/PTQ2/QAT2 each 45,320 B (file overhead included). Actual weights/bias bytes: float 162,968; quantised each 41,048.

Hardware hypotheses recorded in conversation before benchmarking the team's Float32 model (after demo hardware testing): SRAM fastest; flash/PSRAM more cache-sensitive; SIMD accelerates quantised inference, notably SRAM; float expected to fit SRAM. These are not blind predictions for the demo, which was already measured.

| Model | Laptop accuracy | Board C accuracy | C prediction agreement | Status |
|---|---:|---:|---|---|
| float | 90.00% | 90.00% | 120/120 | Benchmarked |
| ptq8 | 90.00% | 90.00% | 120/120 | Benchmarked |
| ptq2 | 37.50% | 37.50% | 120/120 | Benchmarked |
| qat2 | 84.17% | 84.17% | 120/120 | Benchmarked |

Float INFO: CPU 240 MHz, SRAM free 332344 B, largest contiguous 278516 B, PSRAM 8388608 B, PSRAM free 8115756 B, largest 7995380 B; activation buffers 8192 B; C only. All three memory placements succeeded. `results_float.json` saved.

| Float placement | Warm avg µs (min/max) | Cold avg µs (min/max) |
|---|---:|---:|
| Flash | 6465.2 (6462/6468) | 6465.3 (6462/6469) |
| SRAM | 2241.6 (2240/2245) | 2243.7 (2242/2248) |
| PSRAM | 3971.0 (3966/3972) | 3971.5 (3967/3973) |

Float SRAM ~2.88× faster than flash, ~1.77× faster than PSRAM. Warm/cold differences negligible in this run; investigate actual cache effects, don't assume predicted behavior. Subsequent notebook verification confirmed 120/120 identical float predictions.

### Quantised model board benchmarks — 8 December 2026

All three models reported 41,048 B weights and biases. Each completed all 18 configurations; all four team models therefore completed 60 configurations in total.

| Model | C correct/120 | ANSI correct/120 | SIMD correct/120 | ANSI / SIMD agreement with C |
|---|---:|---:|---:|---:|
| PTQ8 | 108 | 108 | 108 | 120/120 each |
| PTQ2 | 45 | 45 | 45 | 114/120 each |
| QAT2 | 101 | 103 | 103 | 116/120 each |

| Placement/kernel | PTQ8 warm/cold µs | PTQ2 warm/cold µs | QAT2 warm/cold µs |
|---|---:|---:|---:|
| Flash C | 3898.9 / 3899.7 | 3898.7 / 3899.4 | 3898.9 / 3899.7 |
| Flash ANSI | 2866.1 / 2867.4 | 2866.3 / 2867.5 | 2866.1 / 2867.5 |
| Flash SIMD | 2097.0 / 2111.1 | 2097.1 / 2111.1 | 2097.2 / 2111.2 |
| SRAM C | 3269.6 / 3272.6 | 3269.2 / 3272.4 | 3269.3 / 3272.2 |
| SRAM ANSI | 2245.9 / 2248.0 | 2245.9 / 2248.1 | 2245.9 / 2248.0 |
| SRAM SIMD | 636.7 / 639.0 | 636.7 / 639.0 | 636.8 / 639.0 |
| PSRAM C | 3711.2 / 3714.9 | 3710.9 / 3714.7 | 3711.2 / 3714.9 |
| PSRAM ANSI | 2687.2 / 2688.6 | 2687.3 / 2688.5 | 2687.3 / 2688.6 |
| PSRAM SIMD | 1264.9 / 1271.3 | 1264.9 / 1271.4 | 1264.8 / 1271.2 |

Raw JSON files saved: results_ptq8.json, results_ptq2.json, results_qat2.json. Min/max timings are retained in those files. Plain-C accuracy matches laptop accuracy for all three; subsequent notebook verification confirmed 120/120 agreement for each. No measurable latency advantage for 2-bit weights stored as int8. SRAM SIMD is fastest for each quantised model. Second independent run completed for every model.

## Assignment 4 — Analysis and repeatability

- [x] Collect PTQ8/PTQ2/QAT2 results.
- [x] Repeat hardware benchmarks; both runs preserved separately, original JSON restored.
- [x] Verify 120/120 plain-C prediction agreement for all four models.
- [x] Analyse flash/SRAM/PSRAM and warm/cold timing; all placements succeeded.
- [x] Compare C/ANSI/SIMD speed-ups and prediction agreement.
- [x] Generate placement.png and verdict.png; choose PTQ8 + SRAM + SIMD.
- [x] Distinguish physical int8 storage from theoretical packed storage: 40,640 weights × 2 bits / 8 + 102 int32 biases × 4 = 10,568 B (excluding metadata/alignment). No bit packing implemented.
- [ ] Record team contributions, software versions, report answers Q1–Q13, final video and repository audit.

### Tasks 7–9 results

All four models fit in SRAM and PSRAM. SRAM fastest and flash slowest with plain C; cold penalty negligible in this benchmark. Float SRAM C 2241.6 µs versus PTQ8 SRAM C 3269.6 µs: float is 1.46× faster with this scalar implementation. ANSI ~1.46× faster than C for quantised models; SIMD 5.14× (PTQ8), 5.13× (PTQ2/QAT2). PTQ8 retains 120/120 agreement; PTQ2 114/120 and QAT2 116/120 for each ESP-NN kernel versus C. Both placement.png and verdict.png generated. Task 9 notebook packed sizes approximate (40,742 and 10,185 B); bias-aware sizes 41,048 and 10,568 B respectively.

Recommendation: PTQ8 + SRAM + SIMD, 90% accuracy, 636.7 µs warm latency, 41,048 B model weights/biases, 74.81% storage reduction and 3.52× speed-up versus best float. QAT2 SIMD accuracy 85.83%, no actual storage advantage. Synthetic data limits real-world generalisation.

### Repeatability — 8 December 2026

All four models measured twice. Original results restored after preserving both runs under benchmark_repeat/<model>_run1.json and <model>_run2.json. All reported accuracies and agreement counts unchanged. Exact prediction arrays across runs have not yet been compared.

| Placement/kernel | Float run 2 warm/cold µs | PTQ8 run 2 warm/cold µs | PTQ2 run 2 warm/cold µs | QAT2 run 2 warm/cold µs |
|---|---:|---:|---:|---:|
| Flash C | 6465.2 / 6465.3 | 3898.9 / 3899.7 | 3898.6 / 3899.3 | 3898.9 / 3899.7 |
| Flash ANSI | — | 2866.1 / 2867.4 | 2866.2 / 2867.5 | 2866.2 / 2867.5 |
| Flash SIMD | — | 2097.0 / 2111.2 | 2097.1 / 2111.2 | 2097.2 / 2111.2 |
| SRAM C | 2241.7 / 2243.7 | 3269.4 / 3272.6 | 3269.2 / 3272.2 | 3269.4 / 3272.2 |
| SRAM ANSI | — | 2245.9 / 2248.1 | 2245.9 / 2248.1 | 2245.9 / 2248.0 |
| SRAM SIMD | — | 636.7 / 638.9 | 636.8 / 639.0 | 636.8 / 639.0 |
| PSRAM C | 3971.1 / 3971.6 | 3711.2 / 3714.9 | 3711.0 / 3714.6 | 3711.2 / 3715.0 |
| PSRAM ANSI | — | 2687.2 / 2688.6 | 2687.2 / 2688.5 | 2687.3 / 2688.5 |
| PSRAM SIMD | — | 1264.9 / 1271.5 | 1264.9 / 1271.5 | 1264.9 / 1271.4 |

Maximum absolute change in reported mean latency: float 0.1 µs; PTQ8, PTQ2, QAT2 0.2 µs each. 60 configurations per run (120 total). Board last flashed with PTQ8.

## LLM interaction log — assignment-required questions and predictions

| Assignment prompt | LLM response / prediction | Observed result or correction |
|---|---|---|
| Task 4: Predict PTQ accuracy as weight precision decreases | 6-bit: 85–90%; 4-bit: 75–90%; 3-bit: 55–80%; 2-bit: 25–60%. 8-bit was already verified at 90%. | 6, 4 and 3 bits all achieved 90.83%; the LLM underestimated robustness. 2-bit achieved 37.50%, within the predicted range. |
| Task 5: Explain why the STE expression x+(q-x).detach() works | Forward evaluates to the quantised value q; the detached difference contributes no gradient, so the backward derivative through x is one. | Used in QAT; 2-bit accuracy recovered to 84.17%. |
| Tasks 7–8: Predict memory placement and kernel performance | SRAM expected fastest; external memory expected more sensitive to cold cache; SIMD expected to accelerate integer inference, especially in SRAM; float expected to fit SRAM. | Prediction recorded before team-model benchmarking, after demo testing. Float fit SRAM and SRAM was fastest, but cold penalties were negligible. All quantised models confirmed SRAM fastest; SIMD ~5.13–5.14× faster; cold differences remained small. |

Troubleshooting and fixes are documented separately above.

## Submission checklist

- [ ] Completed notebook with outputs.
- [ ] Four models and four team-model JSON files.
- [ ] Exact uploaded sketch, including RX fix; preserve generated headers for each model if possible.
- [ ] PDF: four plots, tables Tasks 6–9, Q1–Q13, TODO explanations, troubleshooting, LLM log, contributions.
- [ ] 3–5 minute video: at least PTQ2/QAT2, INFO, completed runs; all four members speak.
- [ ] GitHub link and combined submission by 13 Dec 2026, 11:59 PM.

