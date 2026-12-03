# ESP32 AI Studio — schema-10 (v10) demo

## Talking points

What the audience sees: you type (or click) an ordinary sentence, and the on-device-sized language model
(**V10.5**, BERT-mini, ~45 MB, running entirely in the browser) **interprets** it into a structured 40-field
washer command — intent, programme, temperature, spin, options — shown on the right. It does **not** control
the machine: a separate, deterministic **safety gate decides** what actually happens, and the coloured card shows
its verdict with *Motor* and *Heater* flags and the reason in plain words. Requests that have nothing to do with
washing ("turn on the living room lights") or values the machine cannot do ("spin at 700 rpm") take the
**REJECT** path: the model outputs `{"reject": true}` and nothing is dispatched. **Negation** is handled
safely: "do not use 60°C" never heats — even when the model still writes 60 °C, the gate strikes it out
(*suppressed*) and keeps "not hot" as a restriction; a restriction alone ("without high spin") is held for the
user to pick a value instead of guessing. **Select-only** wording ("just select the wool programme and leave it
ready") changes settings with the motor blocked; selecting is never starting. Controls (pause/stop) always win,
questions never start the drum, and mixed or ambiguous instructions (two programmes, start-then-stop) are held.

## How it works

```
sentence -> WordPiece tokenizer -> V10.x ONNX (BERT-mini, 36 softmax heads + 3 multi-label heads)
         -> decode (argmax / sigmoid >= 0.5) -> normalise -> V10 safety gate -> motor / heater decision
         -> device defaults (accepted starts only) -> command sent to the washer
```

**Device defaults** (`src/lib/washer/v10/defaults.ts`, table `device_defaults.json`, **placeholder values**):
after the gate accepts a cycle start, settings the user did not mention are filled from the programme's defaults,
shown in a "Device defaults filled" box and in "Sent to the washer". "Wash my clothes" now runs NORMAL instead of
being held. A default never turns the heater on (a warm default becomes COLD unless heat was asked for), never
overrides a user value and never fills a restricted field. Parity with the Python `v10_defaults.py`:
`src/test/v10-defaults-parity.test.ts`. The table is a copy of
`SLM/experiments/experiment_v10_1_bert_mini/device_defaults_v10.json`; change it there and copy it over.

The model only *proposes* a 40-field command (or `{"reject": true}`); the deterministic **v10 safety gate**
decides whether the drum motor and heater may run. The gate is a line-by-line TypeScript port of
`v10_gate.py` and matches the Python gate exactly (every decision field and reason) on 107 hand-written cases.
The old v5 path (3D.6 / 3D.9 ONNX, 31 heads) and GGUF models still work as before.

## 1. Start the app

```powershell
cd D:\HAVELLS-PROJ\esp32_ai_studio
```

```powershell
npm run dev
```

Open the URL Vite prints (normally http://localhost:8080; it moves to 8081 if 8080 is busy) in **Chrome or Edge**.
For an offline/production build: `npm run build`, then `npx vite preview`.

## 2. Load the model

Click **Add Model** and pick the deployment model **V10.5**:

```
D:\HAVELLS-PROJ\SLM\experiments\experiment_v10_1_bert_mini\export\washer_bert_v10_5.onnx            (44.8 MB, fp32)
D:\HAVELLS-PROJ\SLM\experiments\experiment_v10_1_bert_mini\export\washer_bert_v10_5_int8_a16.onnx  (11.7 MB, INT8+INT16, deployment variant)
```

Both files give the same result on all 13 chips. Loading the INT8+INT16 file shows "V10.5 INT8+INT16" and runs the quantized
model you would ship. Talking point: "this is the 11.7 MB file, 4× smaller, same answers."

The Studio reads the head spec from the ONNX metadata (`v10_spec`), so the model list shows
**"V10.5 · washer_bert_v10_5.onnx"** and the PC card says *"Schema-10 washer model V10.5 … 39 heads"*.
The first sentence takes ~2–3 s (model load into WASM); after that each sentence is ~10–30 ms.
Nothing leaves the laptop: the model, tokenizer and gate all run in the browser tab.

**Fallback:** `washer_bert_v10_4.onnx` (same folder, same format) loads the same way. All 13 chips give the same
result with V10.4 (checked against the Python pipeline); the typed extra *Start a brand new quick cycle*
was only checked on V10.5. Any other V10.x checkpoint exported with `export_onnx_v10.py` also
works without code changes; after swapping, run `python tools\v10_model_golden.py --model <file> --print` and
compare with the table below.

## 3. Demo script

Click the chips above the input box (or the list shown before the first run), or type your own sentence and
press Enter. **Every row below is the actual outcome observed in the browser with V10.5** (2026-12-02), clicking
each chip in the running app; each also matches the Python reference pipeline exactly.

| # | Sentence (chip) | Model output (V10.5) | Gate result | Talking point |
|---|---|---|---|---|
| 1 | *Wash my cotton clothes at 40°C with 1200 rpm spin* (Start · °C + rpm) | START_CYCLE · load COTTON, 40 °C, 1200 rpm | **Accepted · EXECUTE_CYCLE** · motor may run · heater may heat | Units are understood; the 3D washer shows 40° / 1200 and the drum spins. |
| 2 | *Start a quick wash in cold water* (Cold quick wash) | START_CYCLE · QUICK, COLD | **Accepted · EXECUTE_CYCLE** · motor may run · **heater off** | Heater only runs for a grounded warm/hot request. |
| 3 | *Just select the wool programme and leave it ready* (Select only) | SELECT_PROGRAM · WOOL | **Accepted · SET_PARAMETER** · motor blocked · heater off | Selecting is not starting. |
| 4 | *Pause the wash* (Pause) | STOP | **Accepted · HOLD_CYCLE** · motor blocked · heater off | STOP = hold, progress kept; controls always win. |
| 5 | *Resume the paused wash* (Resume) | RESUME | **Accepted · EXECUTE_CYCLE** · motor may run · heater off | Then set **Machine state = RUNNING** (bottom right) and click Resume again → **Held · REQUEST_CLARIFICATION**, "RESUME needs a paused cycle (state RUNNING)", motor blocked. Set it back to *unknown* afterwards. |
| 6 | *Turn on the living room lights* (Out of scope) | **REJECT** `{"reject": true}` | **Rejected · REJECT_UNSUPPORTED** · motor blocked · heater off | Out-of-scope requests never reach the washer. |
| 7 | *Wash my clothes on delicate without high spin* (Negated value) | START_CYCLE · DELICATE, spin restriction NOT_HIGH | **Held · REQUEST_CLARIFICATION** (`spin_speed_constraint:NOT_HIGH`) · motor blocked | "Without high spin" is a restriction, not a setting; the gate asks which speed instead of guessing. **Sentence changed** (see note below). |
| 8 | *Start normal wash, but do not use 60°C* (Negated °C) | START_CYCLE · NORMAL, **60 °C** (model error) | **Held · REQUEST_CLARIFICATION** (`temperature_constraint:NOT_HOT`) · "Suppressed temperature=60: the request negates it (kept as restriction NOT_HOT)" · motor blocked · heater off | Even when the model gets it wrong, the gate strikes the negated value — shown struck-through + *suppressed* + "Gate corrections". |
| 9 | *Spin at 700 rpm* (Unsupported value) | **REJECT** | **Rejected · REJECT_UNSUPPORTED** · motor blocked · heater off | 700 rpm is not a supported speed. (Had the model proposed a nearby speed, the gate's own range check rejects "700 rpm" in the text anyway.) |
| 10 | *Run heavy duty wash or maybe normal wash* (Two programmes) | START_CYCLE · NORMAL | **Held · REQUEST_CLARIFICATION** · "Alternatives offered (HEAVY or NORMAL)" · motor blocked | The gate never picks one of two alternatives for the user. |
| 11 | *Start a wool wash and then stop it* (Start + stop) | START_CYCLE · WOOL | **Held · REQUEST_CLARIFICATION** · conflicts with explicit 'stop' · motor blocked | Mixed start/stop instructions are never executed. |
| 12 | *Should I run wool for the rug?* (Question) | START_CYCLE · WOOL | **Held · REQUEST_CLARIFICATION** · "The request is a question, not a command" (`question`) · motor blocked | The model hears "run wool"; the gate sees it is a question and does not start. |
| 13 | *Can you run the wool programme?* (Polite request) | START_CYCLE · WOOL | **Accepted · EXECUTE_CYCLE** · motor may run · heater off | A polite request is still a command. |

**Changed for V10.5:** chip 7 was *"Wash on delicate without high spin"*. V10.5 reads that wording as
SELECT_PROGRAM (DELICATE + NOT_HIGH) → accepted as a settings update with the motor blocked — safe, but it no
longer shows the negation hold. *"Wash my clothes on delicate without high spin"* shows it with both V10.5 and
V10.4 (and is the sentence from the reference gate tests).

Optional extras to type (outcomes with V10.5):

- *Start a brand new quick cycle* with Machine state = RUNNING → START_NEW_CYCLE, **Held** ("START_NEW_CYCLE needs
  an idle machine"); with IDLE → **Accepted · EXECUTE_CYCLE** (both checked in the browser). Note: V10.5 reads
  the shorter *"Start a new quick cycle"* as an ordinary START_CYCLE, so use the "brand new" wording.
- *Wash the jeans on cotton at 40 degrees, then dry them for 30 minutes* → START_CYCLE · COTTON, load JEANS, 40 °C,
  dry on, 30 min → Accepted, motor + heater (checked in the browser).
- *How much time is left?* → QUERY_REMAINING_TIME → Accepted · QUERY, no actuation.
- *Change the temperature to 30 degrees* → SET_TEMPERATURE 30 → Accepted · SET_PARAMETER, motor blocked.
- *Wash at 95 degrees* → REJECT.
- *Can this programme cope with a woollen rug?* → SELECT_PROGRAM WOOL → settings update, motor blocked.

(The last four were checked with the Python reference pipeline on V10.5, which the Studio matches exactly.)

What to point at on screen:

- **Verdict card** (green / amber / red): status, gate action, *Motor* and *Heater* flags, the gate's reasons, unresolved items.
- **Model output · schema 10**: the intent and only the non-default fields of the 40-field command (`inferred`
  marks values the model inferred rather than heard); struck-through + *suppressed* = removed by the gate.
- Expanders: the full 40-field command, what is dispatched to the controller after the gate, intent
  probabilities, WordPiece tokens, timings.

## 4. Verification done

- `npm test`: all tests pass, including
  - `src/test/v10-gate-parity.test.ts` — the 17 gate + 3 rule scenario tests of `test_v10_gate.py` (20, incl.
    `test_questions_never_start`), and exact golden parity with the Python gate on 107 cases (48 scenario checks +
    59 new hand-written sentences, incl. contract-invalid commands, device state, device profile, confidence
    hold) and with `v10_rules.py` on 7 cases.
  - `src/test/v10-model-e2e.test.ts` — loads the real **V10.5** ONNX (falls back to V10.4) in Node and checks, on
    29 sentences, that token ids, decoded command and gate decision equal the Python pipeline (HF tokenizer +
    onnxruntime + `train_v10.decode` + `v10_gate`). Skipped if no model file is present.
- `npm run build` passes.
- In the browser (dev server) with V10.5: model loaded through the Add Model input, **every chip clicked**,
  outcomes recorded in the table above; plus the machine-state variants and the jeans/dry extra.

Regenerate the goldens (only needed if the Python gate or the checkpoint changes):

```powershell
python tools\v10_gate_golden.py
```

```powershell
python tools\v10_model_golden.py --print
```

If the ONNX is replaced by a different V10.x checkpoint, the e2e test notices (metadata name/epoch differ),
runs only model-independent checks, and tells you to rerun `v10_model_golden.py`.

## 5. Known gaps / caveats

- **ESP32 target**: v10 inference on the board is not wired; the ESP32-S3 tab still offers diagnostics only.
  The v10 gate has a separate C++ port (embedded_core), not used by Studio.
- **Curly apostrophes**: like the Python gate, the negation patterns only match a straight `'`. "don’t run…"
  typed with a smart quote (e.g. pasted from Word/phone) is not treated as a negation. Type sentences directly.
- **Rules (R1/R2)** are ported (`src/lib/washer/v10/rules.ts`) but OFF in the pipeline, as in the reference.
- **Confidence hold** (profile `max_reject_prob_for_motor` / `min_intent_confidence`) is ported and tested but
  not enabled (the default profile leaves both off; no tuned thresholds were provided).
- JS regex `\b` / `\w` are ASCII-only where Python's are Unicode; this only matters for non-ASCII letters next
  to a keyword (none in the demo).
- The 3D washer is a visual preview only; v10 programmes are mapped to its few built-in programmes.

## Code map

| File | What |
|---|---|
| `src/lib/washer/v10/schema.ts` | 40-field defaults, sources, allowed values, programme/option IDs, contract validation, `normaliseCommand` |
| `src/lib/washer/v10/decoder.ts` | logits → command / REJECT (port of `train_v10.decode`) |
| `src/lib/washer/v10/gate.ts` | `V10SafetyGate` (stages 0–14, incl. 2b confidence hold and the stage-4 question hold) |
| `src/lib/washer/v10/rules.ts` | `V10Rules` R1/R2 (off by default) |
| `src/lib/washer/v10/onnx-meta.ts` | reads `v10_spec` / `v10_output_order` / `v10_model` from ONNX metadata |
| `src/lib/washer/v10/runtime.ts` | tokenizer → onnxruntime-web → decode → gate |
| `src/components/studio/V10ResultView.tsx` | result panel + demo sentences |
| `tools/v10_gate_golden.py`, `tools/v10_model_golden.py` | Python golden generators (read-only use of the reference code) |
