# Feasibility test: a transformer language model running on a physical ESP32

Before building the washer model, we checked that real neural language-model inference can run on a microcontroller. The test ran a full 5-layer LLaMA-style transformer with BPE tokenization, Flash-resident weights and a static KV cache. It is a historical feasibility benchmark, not the washer model.

| Item | Value |
|---|---|
| Board | ESP32-D0WD-V3 (classic ESP32, Xtensa LX6 dual-core @ 160 MHz, 4 MB SPI flash, **no PSRAM**) |
| Model | TinyStories 260K: about 260 K parameters, 5-layer LLaMA architecture, 1,056,540-byte FP32 checkpoint |
| Tokenizer | 512-token BPE (6,227-byte binary) |
| Throughput | **~3.8 tokens/s** at an 8-token context (Generation-v1, from log timestamps) |
| | **2.083 tokens/s** at a 64-token context (Generation-v2, timed with `esp_timer`, including watchdog yields) |
| Output | Prompt `"Once"` → `"Once upon a time, there was a little girl named Lily. She lo…"` |
| Stability | Stable under FreeRTOS, with no task-watchdog timeouts |

| 1. Checkpoint parsing and tokenizer init | 2. Autoregressive generation and throughput |
| :---: | :---: |
| ![ESP32 model and tokenizer initialization](../docs/assets/esp32_generation_log_1.png) | ![ESP32 generation output and throughput](../docs/assets/esp32_generation_log_2.png) |

## Files

| Path | What |
|---|---|
| `esp32_llm_runtime/` | ESP-IDF project: the complete C++ transformer runtime (`main/esp32_llm_runtime.cpp`), model and tokenizer linked in as C arrays (`main/model/`), and `generate_model.py` (binary → C header converter) |
| `model/` | `stories260K.bin` checkpoint and `tok512.bin` tokenizer |
| `matmul_reference.py`, `rmsnorm_reference.py` | NumPy references used to check the C++ kernels |

**What it shows for the washer project:** the toolchain, Flash weight addressing and FreeRTOS scheduling all work on the oldest and smallest target. The washer model (BERT-mini, 11.7 MB INT8+INT16) targets the much larger **ESP32-S3 N32R16V** (32 MB flash, 16 MB PSRAM). Its on-device latency and memory are the next milestone.
