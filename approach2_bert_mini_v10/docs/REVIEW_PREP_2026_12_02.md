# Havells review — briefing (prepared 2026-12-02, overnight)

## One-line story

A 11.3 MB on-device language model turns everyday washer requests into a structured 40-field command, and a deterministic safety gate decides what the machine may actually do. On sentences written by the team that the model never saw, it gets **73% of commands exactly right**, with **1 unsafe case in 200**.

## Headline numbers (current model: V10.5, BERT-mini, INT8+INT16)

| What | Result |
|---|---|
| Model size on device | **11.3 MB** (FP32 44.7 MB, FP16 22.4 MB, 7.8 MB with INT4 embeddings) |
| v10 synthetic test (3,946) | 92.3% whole-command exact match |
| 170 hand-written everyday sentences | 85.9% |
| **200 fresh team-written sentences, scored once** | **73.1%** (previous model V10.1: 54.6%) |
| Unsafe motor/heater decisions on those 200 | **1** (V10.1: 2), with the question rule added afterwards |
| Hand-written safety audits (28 + 44 cases) | **0 unsafe** |
| Safety gate | Python reference = C++11 port (437 golden cases) = Studio TypeScript (107 cases) |

## Demo (ESP32 AI Studio, runs in the browser, offline)

**Run:** `cd D:\HAVELLS-PROJ\esp32_ai_studio`, then `npm run dev`. Open the printed URL, click **Add Model**, and choose `SLM\experiments\experiment_v10_1_bert_mini\export\washer_bert_v10_5.onnx`. To show the shipped size, choose `washer_bert_v10_5_int8_a16.onnx` (11.7 MB, INT8+INT16) from the same folder. It gives the same results on all 13 demo sentences.

The 13 one-click demo sentences and their verified outcomes are in `esp32_ai_studio\DEMO.md`. The fallback model is `washer_bert_v10_4.onnx`.

Points to show:
- **Interpret, then gate:** a normal start with °C and rpm.
- **Select-only never starts:** "just select wool and leave it ready".
- **Pause always wins.**
- **Out-of-scope request → REJECT:** "turn on the living room lights".
- **Unsupported value → REJECT:** "spin at 700 rpm".
- **Negation never heats:** "do not use 60°C".

## How we got here (for the "process" question)

1. **v5 model (3D.9):** 84% on its own synthetic test, but 24% on the team's v10 schema. We moved to v10.
2. **V10.1:** 93% on v10 synthetic, but only 55% on fresh team wording.
3. **Real-wording rounds V10.2 → V10.5:** an augmentation round each time, with a gate safety fix each time.
4. **Seed study:** 4 seeds per model, to separate real differences from noise.
5. **Fresh held-out set:** 200 team-written sentences, used once to choose the deployment model.

## Be ready to say (honest limits)

- **Not run on the ESP32-S3 yet.** The ESP-DL export and on-device latency, memory and accuracy are the next milestone. The C++ gate already compiles for the S3 toolchain.
- **Imperfect on new wording.** On new wording, 27% of commands are not fully right. Most misses are a detail (a programme name, a duration); the gate holds rather than guessing.
- **Synthetic training data.** Real user data is the biggest lever.
- **Device defaults are placeholders.** Since 2026-12-03 a step after the gate fills unmentioned settings: "Wash my clothes" runs NORMAL with default spin, water, duration and rinses. The values in `device_defaults_v10.json` must be verified with Havells per machine. A default never turns the heater on.
- **Remaining confusion:** "add a soak / add prewash" (setting vs start), conditional requests, and some questions. The gate now covers questions and "add …" wording; the rest needs data.

## Next steps to propose

1. ESP-DL export of the INT8+INT16 model, then on-device latency and memory on the N32R16V.
2. Firmware adapter integration with the machine controller.
3. Collect real user utterances (even 500), label them, and retrain.
4. Replace the placeholder device defaults with Havells' real per-programme values, and set the per-model device profile (which of the 61 programmes each machine supports).
