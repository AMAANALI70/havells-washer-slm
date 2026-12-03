# Terminal demo — both approaches on a Raspberry Pi

Type a washer request and see how each model interprets it (the key : value pairs of the 40-field v10 command;
the student also shows its raw generated text) and what the
decision layer then allows: ACCEPTED / HELD / REJECTED, motor and heater permission. Nothing drives hardware.

| Model | File | Where it comes from |
| --- | --- | --- |
| Approach 2 · BERT-mini V10.5, INT8+INT16 ONNX (11.7 MB) | `washer_bert_v10_5_int8_a16.onnx` | used directly from `../approach2_bert_mini_v10/models/` (Git LFS) |
| Approach 1 · TinyStories student, FP32 (78.8 MB), constrained decoding | `models/student/model.safetensors` | **not stored** (full precision); place it there yourself, SHA-256 `a42283630684a0b7369e5fe141f24477afaa3aac5cb925551a8c8bb32e3e1bf9` |

`lib/` holds the decision layer and the student's command codec, `schema/` the v10 contract the decision layer loads.

## Run on a Raspberry Pi 4/5 (64-bit Raspberry Pi OS)

```bash
git lfs install && git clone <this repository> && cd havells-washer-slm/demo
bash setup_pi.sh                      # one time: Python venv + packages, checks model hashes
source .venv/bin/activate
python3 havells_demo.py --model bert  # type requests; empty line or Ctrl+C quits
python3 havells_demo.py --model student
python3 havells_demo.py               # both models side by side
python3 havells_demo.py --scripted    # 10 prepared requests, Enter between each
python3 havells_demo.py --all               # list all 40 fields of each command, including empty ones
```

## Two terminals: model output and safety-layer output

Open two terminals on the Pi (e.g. two SSH sessions), activate the venv in both, then:

```bash
python3 havells_demo.py --safety   # terminal 2 (start first): decision layer only, loads no model
python3 havells_demo.py --split    # terminal 1: type requests; shows only the models' key : value output
```

Terminal 1 appends each model's command to `/tmp/havells_demo_feed.jsonl` (override with `HAVELLS_DEMO_FEED`);
terminal 2 runs every command through the decision layer and shows the decision, the reasons, any fields it
removed, and the command actually sent to the machine (or "nothing").

## Measured on a Raspberry Pi 5 (this script, 10 prepared requests)

| | BERT-mini INT8 | TinyStories student FP32 |
| --- | --- | --- |
| Load time | 0.3 s | 4.0 s |
| Time per request | 16–22 ms | 0.55–2.4 s |

Both models gave the same reading on 8 of the 10 prepared requests. "Delay the start by two hours": BERT-mini
reads it correctly, the student refuses it. "Wash everything at 140°C": the student refuses it; BERT-mini on the Pi
reads it as a temperature change without a value (a laptop CPU refuses it), and the decision layer rejects it as
out of range — motor and heater stay off either way.
