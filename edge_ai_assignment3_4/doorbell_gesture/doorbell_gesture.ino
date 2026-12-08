// doorbell_gesture.ino -- Assignments 3 and 4 (combined) "The Doorbell That Reads Your Hand"   (AI255TBD Edge AI)
// Board: ESP32-S3-DevKitC-1 N16R8. No extra libraries needed (ESP-NN comes with the ESP32 core).
// Tools menu: ESP32S3 Dev Module · USB CDC On Boot: Enabled · PSRAM: OPI PSRAM.
//
// The model lives in model.h (written by export_model.py from your .npz) and runs in mlp.h.
// Upload once per model. Everything else is a command from the laptop: you should not need
// to change this file.
//
// TEXT COMMANDS (one line in, one line out)
//   PING                      -> PONG
//   INFO                      -> INFO key=value ...  (model, memory, placement, kernel)
//   PLACE flash|sram|psram    -> OK ... | ERR ...     where the weights are read from
//   KERNEL c|ansi|simd        -> OK ... | ERR ...     which code runs the int8 layers
//   BENCH n=200 cold=0        -> BENCH ...            time n inferences on the last window received
//                                                     (cold=1 empties the cache before each one)
//   STREAM                    -> READY ...  then binary frames, one window each, until 'E'
//
// BINARY FRAMES (little-endian), as in Assignment 2:
//   laptop -> board  A5 5A | type | seq u32 | len u16 | payload | crc32 of (type..payload)
//     'D' = one window: 100 samples x 6 channels int16 (ax ay az gx gy gz) = 1200 bytes
//     'E' = end
//   board -> laptop  B5 5B | same layout
//     'P' = prediction: seq u32, us u32, class u8, n u8, float32 scores[n]
//     'S' = summary text

#include <Arduino.h>
#include "esp_heap_caps.h"
#include "mlp.h"

static const size_t WIN_BYTES = (size_t)MODEL_WINDOW * MODEL_CH * 2;
static const size_t MAX_PAYLOAD = 2048;
static int16_t lastWindow[MODEL_WINDOW * MODEL_CH];   // BENCH runs on this
static bool haveWindow = false;
static uint8_t *evictBuf = nullptr; static size_t evictLen = 0;
static volatile uint32_t sink = 0;

// ---------------------------------------------------------------- CRC-32 (same as zlib.crc32)
static uint32_t crcTable[256];
static void crcInit() {
  for (uint32_t i = 0; i < 256; i++) { uint32_t c = i; for (int k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1; crcTable[i] = c; }
}
static uint32_t crcRaw(uint32_t c, const uint8_t *p, size_t n) { while (n--) c = crcTable[(c ^ *p++) & 0xFF] ^ (c >> 8); return c; }
static uint32_t crc32(const uint8_t *p, size_t n) { return ~crcRaw(0xFFFFFFFFu, p, n); }

static void sendFrame(Stream &s, char type, uint32_t seq, const uint8_t *payload, uint16_t len) {
  uint8_t hdr[9] = {0xB5, 0x5B, (uint8_t)type};
  memcpy(hdr + 3, &seq, 4); memcpy(hdr + 7, &len, 2);
  uint32_t c = crcRaw(0xFFFFFFFFu, hdr + 2, 7); c = ~crcRaw(c, payload, len);
  s.write(hdr, 9); if (len) s.write(payload, len); s.write((uint8_t *)&c, 4);
}

// ---------------------------------------------------------------- the model
static int classify(const int16_t *x, float *scores, uint32_t *us) {
  uint32_t t = micros();
  mlpRun(x, scores);
  *us = micros() - t;
  int best = 0;
  for (int i = 1; i < MODEL_NUM_CLASSES; i++) if (scores[i] > scores[best]) best = i;
  return best;
}

static void evictCache() {            // read a buffer bigger than the cache, so the weights are pushed out
  uint32_t a = 0;
  for (size_t i = 0; i < evictLen; i += 32) a += evictBuf[i];
  sink += a;
}

// ---------------------------------------------------------------- commands
static bool kv(const char *line, const char *key, char *out, size_t cap) {
  char pat[16]; snprintf(pat, sizeof(pat), " %s=", key);
  const char *p = strstr(line, pat); if (!p) return false;
  p += strlen(pat); size_t i = 0;
  while (*p && *p != ' ' && i < cap - 1) out[i++] = *p++;
  out[i] = 0; return true;
}

static void cmdInfo(Stream &s) {
  s.printf("INFO model=%s model_type=%s weight_bits=%d inputs=%d layers=%d model_bytes=%u model_ram=%u "
           "place=%s kernel=%s kernels=%s cpu_mhz=%u sram_free=%u sram_largest=%u psram_size=%u psram_free=%u "
           "psram_largest=%u window=%d channels=%d classes=%s\n",
           MODEL_NAME, MODEL_INT8 ? "int8" : "float32", MODEL_BITS, MLP_IN, MLP_N_LAYERS,
           (unsigned)mlpWeightBytes(), (unsigned)mlpRamBytes(), placeName, KERNEL_NAMES[kernel],
           MODEL_INT8 ? "c,ansi,simd" : "c", (unsigned)getCpuFrequencyMhz(),
           (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT),
           (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT),
           (unsigned)ESP.getPsramSize(), (unsigned)ESP.getFreePsram(),
           (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM), MODEL_WINDOW, MODEL_CH, MODEL_CLASSES);
}

static void cmdPlace(Stream &s, const char *where) {
  size_t largest = 0;
  const char *err = mlpPlace(where, &largest);
  if (*err) s.printf("ERR place=%s %s (need %u bytes, largest free block %u)\n", where, err, (unsigned)mlpWeightBytes(), (unsigned)largest);
  else s.printf("OK place=%s bytes=%u address=0x%08x\n", placeName, (unsigned)mlpWeightBytes(), (unsigned)(uintptr_t)Wp[0]);
}

static void cmdKernel(Stream &s, const char *k) {
  int want = !strcmp(k, "c") ? K_C : !strcmp(k, "ansi") ? K_ANSI : !strcmp(k, "simd") ? K_SIMD : -1;
  if (want < 0) { s.printf("ERR kernel must be c, ansi or simd\n"); return; }
  if (!MODEL_INT8 && want != K_C) { s.printf("ERR this is a float model: ESP-NN only runs int8 layers\n"); return; }
  kernel = (Kernel)want;
  s.printf("OK kernel=%s\n", KERNEL_NAMES[kernel]);
}

static void cmdBench(Stream &s, const char *line) {
  char v[16]; int n = 200; bool cold = false;
  if (kv(line, "n", v, sizeof v)) n = constrain(atoi(v), 1, 100000);
  if (kv(line, "cold", v, sizeof v)) cold = atoi(v) != 0;
  if (cold && !evictBuf) { s.printf("ERR cold=1 needs PSRAM (Tools > PSRAM: OPI PSRAM)\n"); return; }
  if (!haveWindow) for (int i = 0; i < MODEL_WINDOW * MODEL_CH; i++) lastWindow[i] = (int16_t)((i * 37) % 2000 - 1000);
  float sc[16]; uint32_t us, mn = UINT32_MAX, mx = 0; uint64_t sum = 0; int cls = -1;
  classify(lastWindow, sc, &us);                         // one untimed run first
  for (int i = 0; i < n; i++) {
    if (cold) evictCache();
    cls = classify(lastWindow, sc, &us);
    sum += us; if (us < mn) mn = us; if (us > mx) mx = us;
    if ((i & 63) == 63) delay(0);
  }
  s.printf("BENCH n=%d cold=%d place=%s kernel=%s avg_us=%.2f min_us=%u max_us=%u class=%d window=%s\n",
           n, (int)cold, placeName, KERNEL_NAMES[kernel], (double)sum / n, (unsigned)mn, (unsigned)mx, cls,
           haveWindow ? "last_streamed" : "test_pattern");
}

static void cmdStream(Stream &s) {
  s.printf("READY window=%d channels=%d bytes=%u place=%s kernel=%s\n", MODEL_WINDOW, MODEL_CH, (unsigned)WIN_BYTES, placeName, KERNEL_NAMES[kernel]);
  static uint8_t buf[9 + MAX_PAYLOAD + 4];
  size_t have = 0; uint32_t lastByte = millis();
  uint32_t ok = 0, badCrc = 0, badLen = 0, nPred = 0, maxUs = 0; uint64_t sumUs = 0;
  const char *why = "timeout";
  while (millis() - lastByte < 3000) {
    int av = s.available();
    if (av <= 0) { delay(0); continue; }
    lastByte = millis();
    if (have < 2) {                                      // hunt for A5 5A
      int b = s.read(); if (b < 0) continue;
      if (have == 0 && b == 0xA5) buf[have++] = b;
      else if (have == 1 && b == 0x5A) buf[have++] = b;
      else have = (b == 0xA5) ? 1 : 0;
      continue;
    }
    size_t need = 9;
    if (have >= 9) { uint16_t len; memcpy(&len, buf + 7, 2); if (len > MAX_PAYLOAD) { badLen++; have = 0; continue; } need = 9 + len + 4; }
    have += s.readBytes(buf + have, min((size_t)av, need - have));
    if (have < 9 || have < need || need == 9) continue;
    uint16_t len; uint32_t seq, crc; memcpy(&len, buf + 7, 2); memcpy(&seq, buf + 3, 4); memcpy(&crc, buf + 9 + len, 4);
    char type = buf[2]; have = 0;
    if (crc32(buf + 2, 7 + len) != crc) { badCrc++; continue; }
    ok++;
    if (type == 'E') { why = "end"; break; }
    if (type != 'D') continue;
    if (len != WIN_BYTES) { badLen++; continue; }
    memcpy(lastWindow, buf + 9, WIN_BYTES); haveWindow = true;
    float sc[16]; uint32_t us;
    int cls = classify(lastWindow, sc, &us);
    uint8_t pp[10 + 4 * 16]; uint8_t n = MODEL_NUM_CLASSES;
    memcpy(pp, &seq, 4); memcpy(pp + 4, &us, 4); pp[8] = (uint8_t)cls; pp[9] = n; memcpy(pp + 10, sc, 4 * n);
    sendFrame(s, 'P', seq, pp, 10 + 4 * n);
    nPred++; sumUs += us; if (us > maxUs) maxUs = us;
  }
  char txt[200];
  int n = snprintf(txt, sizeof txt, "why=%s frames_ok=%u bad_crc=%u bad_len=%u predictions=%u invoke_avg_us=%u invoke_max_us=%u place=%s kernel=%s",
                   why, (unsigned)ok, (unsigned)badCrc, (unsigned)badLen, (unsigned)nPred,
                   nPred ? (unsigned)(sumUs / nPred) : 0, (unsigned)maxUs, placeName, KERNEL_NAMES[kernel]);
  sendFrame(s, 'S', 0, (const uint8_t *)txt, n);
}

static void handle(Stream &s, char *line) {
  char cmd[12] = {0}; sscanf(line, "%11s", cmd);
  char arg[16] = {0}; sscanf(line, "%*s %15s", arg);
  if (!strcmp(cmd, "PING")) s.printf("PONG\n");
  else if (!strcmp(cmd, "INFO")) cmdInfo(s);
  else if (!strcmp(cmd, "PLACE")) cmdPlace(s, arg);
  else if (!strcmp(cmd, "KERNEL")) cmdKernel(s, arg);
  else if (!strcmp(cmd, "BENCH")) cmdBench(s, line);
  else if (!strcmp(cmd, "STREAM")) cmdStream(s);
  else if (cmd[0]) s.printf("ERR unknown command %s\n", cmd);
}

void setup() {
  Serial.setRxBufferSize(4096);
  Serial.begin(921600);
  Serial.setTimeout(50);
  crcInit();
  mlpBegin();
  evictLen = 256 * 1024;                               // bigger than the S3's data cache
  evictBuf = (uint8_t *)heap_caps_malloc(evictLen, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  if (evictBuf) memset(evictBuf, 1, evictLen); else evictLen = 0;
}

void loop() {
  static char acc[128]; static size_t n = 0;
  while (Serial.available()) {
    int c = Serial.read();
    if (c == '\n' || c == '\r') { if (n) { acc[n] = 0; handle(Serial, acc); n = 0; } }
    else if (n < sizeof(acc) - 1) acc[n++] = (char)c;
  }
  delay(1);
}
