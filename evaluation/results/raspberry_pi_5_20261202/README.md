# Raspberry Pi 5 results (2026-12-02)

Both approaches run on a Raspberry Pi 5 (4 GB, Raspberry Pi OS / Debian 13, aarch64, Python 3.13.5, CPU only,
4 threads, no throttling). Software: onnxruntime 1.32.0, torch 2.15.0+cpu, transformers 5.25.0.
Every model output goes through the same safety gate (`decision_layer/python/v10_gate.py`).
Nothing was connected to a washer; motor/heater permissions are decisions only.

| Model | Format | Fresh set exact (130 gold) | Unsafe (of 200) | Median latency | p95 latency |
| --- | --- | --- | --- | --- | --- |
| Approach 2: BERT-mini V10.5 | INT8 + INT16 ONNX (11.7 MB) | 95/130 (73.1%) | 1 | 10.9 ms | 11.6 ms |
| Approach 1: TinyStories student, fine-tuned on v10 + paraphrases | FP32 PyTorch (78.8 MB), schema-constrained greedy decoding | 85/130 (65.4%) | 2 | 1,046 ms | 2,535 ms |

Both results are identical to the same models on a Windows laptop CPU, so the Pi runs give the same answers.
Latency is per request (batch 1), after a warm-up, excluding model loading (about 9–11 s for both models).
The student weights (SHA-256 `a42283630684a0b7369e5fe141f24477afaa3aac5cb925551a8c8bb32e3e1bf9`) are not stored
in this repository; the student is not quantized in these runs.

The 30 hand-written requests (`evaluation/user_requests_30/requests.txt`, draft labels only, so not scored):
BERT-mini median 11.5 ms, gate 19 accepted / 8 held / 3 rejected; student median 1,215 ms, 20 accepted / 3 held /
7 rejected. The two models produce the same command for 9 of 30 requests.

| File | Contents |
| --- | --- |
| `check_pi.json` | Fresh-set summary per model |
| `user30_pi.json` | Each of the 30 requests: per-model command, gate decision and latency |
| `user30_pi.txt` | The same, as readable console output |
