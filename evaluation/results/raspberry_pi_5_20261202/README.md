# Raspberry Pi 5 results (2026-12-02)

Both approaches run on a Raspberry Pi 5 (4 GB, Raspberry Pi OS / Debian 13, aarch64, Python 3.13.5, CPU only,
4 threads, no throttling). Software: onnxruntime 1.32.0, torch 2.15.0+cpu, transformers 5.25.0.
Every model output goes through the same safety gate (`decision_layer/python/v10_gate.py`).
Nothing was connected to a washer; motor/heater permissions are decisions only.

## First run: BERT-mini and FP32 student

| Model | Format | Fresh set exact (130 gold) | Unsafe (of 200) | Median latency | p95 latency |
| --- | --- | --- | --- | --- | --- |
| Approach 2: BERT-mini V10.5 | INT8 + INT16 ONNX (11.7 MB) | 95/130 (73.1%) | 1 | 10.9 ms | 11.6 ms |
| Approach 1: TinyStories student, fine-tuned on v10 + paraphrases | FP32 PyTorch (78.8 MB), schema-constrained greedy decoding | 85/130 (65.4%) | 2 | 1,046 ms | 2,535 ms |

Both results are identical to the same models on a Windows laptop CPU, so the Pi runs give the same answers.
Latency is per request (batch 1), after a warm-up, excluding model loading (about 9–11 s for both models).
The student weights (SHA-256 `a42283630684a0b7369e5fe141f24477afaa3aac5cb925551a8c8bb32e3e1bf9`) are not stored
in this repository; the student is not quantized in this run.

The 30 hand-written requests (`evaluation/user_requests_30/requests.txt`, draft labels only, so not scored):
BERT-mini median 11.5 ms, gate 19 accepted / 8 held / 3 rejected; student median 1,215 ms, 20 accepted / 3 held /
7 rejected. The two models produce the same command for 9 of 30 requests.

## Quantized student (second run, same day)

The student with PyTorch dynamic INT8 quantization of every `nn.Linear` (8 blocks and the tied LM head; per-tensor
weight scales, qnnpack engine; embeddings and LayerNorms FP32), applied at load without retraining. All three
models were run in one session (`check_int8_pi.json`), so latencies are directly comparable.

| Model | Weights in memory | Fresh set exact (130 gold) | Unsafe (of 200) | Median latency | p95 latency | Peak process memory |
| --- | --- | --- | --- | --- | --- | --- |
| BERT-mini V10.5 INT8+INT16 | 11.7 MB | 95/130 (73.1%) | 1 | 10.8 ms | 11.2 ms | 367 MB |
| Student FP32 | 78.8 MB | 85/130 (65.4%) | 2 | 1,046 ms | 2,563 ms | 577 MB |
| Student dynamic INT8 | 73.1 MB | 87/130 (66.9%) | 2 | 518 ms | 1,200 ms | 596 MB |

30 hand-written requests (`user30_int8_pi.json` / `.txt`): student FP32 median 1,247 ms, INT8 603 ms; INT8 gives
the same command as FP32 on 29/30 (the exception, "Run a rinse cycle twice, but don't start a full wash", is held
by the gate either way). The weights barely shrink because the 12.9M-parameter embedding table stays FP32 (and the
quantized LM head keeps its own INT8 copy). Peak memory is the whole Python process, mostly libraries.

## Fully INT8 student (third run, same day)

The token-embedding table reuses the LM head's INT8 values and scale (the two are one tied matrix); position
embeddings are INT8 with per-row scales; rows are dequantized on lookup. Linear layers as in the second run.
Run in one session with BERT-mini (`fresh_int8full_pi.json`, per-request predictions included).

| Model | Weights in memory | Fresh exact (130) | Intent | Rejections (39) | Unsafe motor (200) | Missed starts (55) | Median / p95 latency | Peak memory |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BERT-mini V10.5 INT8+INT16 | 11.7 MB | 95 (73.1%) | 83.1% | 27 | 1 | 12 | 10.8 / 11.2 ms | 367 MB |
| Student INT8, linear layers only | 73.0 MB | 87 (66.9%) | 84.6% | 34 | 2 | 16 | 532 / 1,186 ms | — |
| Student fully INT8 | 33.1 MB | 88 (67.7%) | 84.6% | 34 | 2 | 16 | 524 / 1,241 ms | 593 MB |

Synthetic v10 test (3,946 rows, `v10test_int8full_pi_summary.json`): BERT-mini 3,668 (93.0%), intent 94.8%,
rejections 288/343, median 11.1 ms; fully INT8 student 3,634 (92.1%), intent 94.4%, rejections 326/343, median
687 ms (FP32 student: 3,635). BERT-mini's 3,668 differs from its own ONNX evaluation (3,664) by 4 rows, likely the
onnxruntime version. 30 requests (`user30_int8full_pi.*`): median BERT-mini 12 ms, fully INT8 student 617 ms.
Peak memory includes loading the FP32 checkpoint before quantizing. No washer hardware was connected.

## Files

| File | Contents |
| --- | --- |
| `check_pi.json` | Fresh-set summary per model |
| `user30_pi.json` | Each of the 30 requests: per-model command, gate decision and latency |
| `user30_pi.txt` | The same, as readable console output |
| `check_int8_pi.json` | Fresh-set summary, all three models in one session |
| `user30_int8_pi.json` / `user30_int8_pi.txt` | The 30 requests with all three models |
| `fresh_int8full_pi.json` | Fresh set, BERT-mini + both INT8 students, summary and per-request predictions |
| `v10test_int8full_pi_summary.json` | Synthetic v10 test summary, BERT-mini + fully INT8 student |
| `user30_int8full_pi.json` / `user30_int8full_pi.txt` | The 30 requests, BERT-mini + fully INT8 student |
