# Exp 3D.9 quantization study (2026-12-01)

The Exp 3D.9 checkpoint is **FP32**: 11,219,133 parameters, 44.9 MB. This folder quantizes it to FP16, INT8 and INT4 and compares every variant on the same metrics.

- `quantize_eval.py` builds each variant, writes a packed copy to `models/` (gitignored), and evaluates it.
- `sensitivity_static.py` is the validation-only scan that found which activation breaks INT8.
- `results_validation.json` and `results_test.json` hold the full numbers, including per-head accuracy.

## Variants

| Variant | Weights | Activations / compute | Notes |
|---|---|---|---|
| `fp32` | FP32 | FP32 | Baseline |
| `fp16` | FP16 | FP16 | Real FP16 compute (`model.half()`) |
| `int8_w` | INT8, per-channel | FP32 | Weight-only (simulated) |
| `int8_dynamic` | INT8, per-channel | INT8, dynamic per batch | Real PyTorch fbgemm kernels |
| `int8_static` | INT8, per-channel | INT8 per-tensor, calibrated | ESP-DL-style W8A8 (simulated). Calibrated on 256 **train** rows |
| `int8_static_a16` | INT8, per-channel | INT8, except FFN down-projection input at INT16 | **Recommended for ESP-DL.** ESP-DL supports INT16 layers |
| `int8_static_a16_emb4` | INT8; embedding tables INT4 (group 32) | as above | Smallest near-lossless variant. Only about 60 embedding rows are looked up per request |
| `int4_w` | INT4, per-channel | FP32 | Weight-only (simulated) |
| `int4_g32` | INT4, group size 32 | FP32 | Weight-only (simulated) |
| `int4_mixed` | INT4 g32 encoder; INT8 embeddings and heads | FP32 | Weight-only (simulated) |

"Packed" size is what an embedded runtime stores: two INT4 values per byte, FP16 scales, and biases and LayerNorm in FP32.

## Results — test split (3,000 rows)

The test split is sealed. Every quantization decision, including the INT16 fix, was made on **validation**; test was run once, for reporting.

| Variant | Packed size | vs FP32 | Strict EM | EM excl. constraints | Intent acc. | Macro-F1 | Pipeline EM | Same 31 heads as FP32 |
|---|---|---|---|---|---|---|---|---|
| fp32 | 44.88 MB | 1.0× | **84.33** | 85.20 | 96.77 | 0.897 | **83.47** | 100% |
| fp16 | 22.44 MB | 2.0× | **84.33** | 85.20 | 96.77 | 0.897 | **83.47** | 99.93% |
| int8_w | 11.34 MB | 4.0× | 84.53 | 85.43 | 97.07 | 0.907 | 83.63 | 98.50% |
| int8_dynamic | 11.34 MB | 4.0× | 82.77 | 83.70 | 96.60 | 0.888 | 81.93 | 89.30% |
| int8_static | 11.34 MB | 4.0× | 84.00 | 84.83 | 96.93 | 0.895 | 82.83 | 90.27% |
| **int8_static_a16** | **11.34 MB** | **4.0×** | **84.43** | 85.40 | 97.13 | 0.906 | **83.47** | 97.73% |
| **int8_static_a16_emb4** | **7.81 MB** | **5.7×** | 83.40 | 84.17 | 96.10 | 0.885 | 82.57 | 95.53% |
| int4_w | 5.74 MB | 7.8× | 74.50 | 75.13 | 96.10 | 0.880 | 73.93 | 80.00% |
| int4_g32 | 6.36 MB | 7.1× | 80.47 | 81.40 | 95.73 | 0.863 | 80.13 | 90.97% |
| int4_mixed | 9.92 MB | 4.5× | 82.67 | 83.67 | 96.67 | 0.879 | 82.03 | 92.87% |

Validation shows the same ranking: FP32 89.23, FP16 89.20, `int8_static` 87.20, `int8_static_a16` 89.90, `int8_static_a16_emb4` 88.90, `int4_w` 79.30, `int4_g32` 87.33.

### Safety and robustness (test run)

- **Audit suites:** every variant has **0 unsafe actuations and 0 unsafe approvals** on the 28-case and 44-case audit suites. Exact-match counts:
  - FP32, FP16, `int8_w`, `int8_static_a16`, `int8_static_a16_emb4` and all INT4 variants: 24/28 and 35/44, identical to FP32.
  - `int8_static`: 24/28 and 34/44.
  - `int8_dynamic`: 23/28 and 34/44.
- **Gate outcomes on test:** FP32 accepts 2,577 commands; the variants accept between 2,545 and 2,585.
- **Your 24 sentences:** every variant gives the **same accept/hold decision on all 24** as FP32, and 13 are accepted in every case. The dispatched payload is identical for:

  | Variant | Identical payloads |
  |---|---|
  | FP16 | 24/24 |
  | `int8_w` | 22/24 |
  | `int8_static_a16` | 21/24 |
  | `int8_static_a16_emb4`, `int4_g32` | 20/24 |
  | `int4_mixed` | 19/24 |
  | `int8_dynamic` | 18/24 |
  | `int8_static` | 17/24 |
  | `int4_w` | 14/24 |

  The differences are all in commands the gate already holds.

### CPU latency (this PC, batch 1, unpadded, model forward only)

| Variant | 1 thread median / p95 | 8 threads median |
|---|---|---|
| fp32 | 5.3 / 8.1 ms | 5.6 ms |
| fp16 | 58.1 / 130.6 ms | 49.1 ms |
| int8_dynamic | 10.2 / 13.2 ms | 23.5 ms |

- **Simulated variants:** the other variants are simulated, meaning their weights or activations are rounded but the arithmetic is still FP32, so their PC latency means nothing.
- **FP16 on x86:** this CPU has no fast FP16 matrix path, so FP16 runs about 10× slower here.
- **INT8 dynamic:** the per-call quantization overhead outweighs the gain on such small matrices.
- **ESP32-S3:** none of this transfers to the chip. It has no FP16 vector unit and runs INT8/INT16 through ESP-DL SIMD.

## Findings

1. **FP16 is lossless.** It gives the same metrics as FP32 at half the size, but the ESP32-S3 cannot speed up FP16 compute, so it only helps as a storage format.
2. **Weight-only INT8 is lossless.** It is 4× smaller than FP32, and its +0.2 strict EM is noise.
3. **The INT8 activation loss comes from one tensor.** It is the input of each FFN down-projection (`layer.N.output.dense`, the 1,024-wide post-GELU activation). Its outliers do not fit a single per-tensor INT8 scale. That explains the old "INT8 static ≈88% agreement" result (timeline #16).
   - Validation scan: quantizing every activation except this one gives 97.5% agreement with FP32. Quantizing everything except any other group stays at about 91%.
   - Keeping only those 4 tensors at INT16 (`int8_static_a16`) brings FP32 accuracy back on validation and on test.
4. **Most of the remaining size is the embedding table.** It is 7.95 M of the 11.2 M parameters. Storing it as INT4 group-32 (`int8_static_a16_emb4`) saves 3.5 MB for about −0.9 strict EM. It fits the device well because only the rows for the input tokens are dequantized.
5. **INT4 throughout loses accuracy.**
   - Per-channel INT4 (`int4_w`) loses 10 points of strict EM.
   - Group-32 INT4 (`int4_g32`) still loses about 4 points.
   - INT4 for the encoder compute buys little, since the compute weights are only 3.3 M parameters. Quantization-aware training or KD would be needed to make INT4 usable.

## Recommendation for the ESP32-S3 N32R16V

- **Ship `int8_static_a16`** (11.3 MB): FP32-level accuracy with an ESP-DL-compatible INT8/INT16 mix. It fits the 32 MB flash easily.
- **If flash or PSRAM bandwidth matters more than about 1 point of EM**, use `int8_static_a16_emb4` (7.8 MB).
- **Pruning the vocabulary** to the tokens that appear in the training data would remove most of the 7.8 M embedding parameters at no accuracy cost on the synthetic data. It needs a check on free-form text first.

**Caveat:** every INT8-activation result here is a PyTorch simulation. The real ESP-DL `.espdl` export and on-device accuracy are still pending (timeline #17).

## Reproduce

```bash
python quantize_eval.py --split validation --out results_validation.json
python quantize_eval.py --split test --out results_test.json --pipeline --audits --user-inputs --latency
python sensitivity_static.py
```

This needs the local checkpoint `../kaggle_output_v3/output_exp3d_9/best_validation_model.pt` and the dataset in `data_v5_leakage_controlled/`, both of which are kept out of git.
