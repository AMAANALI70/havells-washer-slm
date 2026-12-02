# UTF-8 decoding and cleaning memory optimization — implementation report

**Date:** 2026-11-11  
**Scope:** Fuse UTF-8 decoding and the initial cleaning pass in `normalize()`. No model, firmware, tokenizer assets, normalization tables, or Python expected outputs were changed.

## Implementation

`wordpiece_tokenizer.cpp` now has a shared scalar decoder returning a codepoint and byte width. `decodeUtf8()` still uses that helper to build the vector required by WordPiece callers. `normalize()` performs a first scan to count the exact retained cleaned codepoints (including three output codepoints for each configured CJK scalar), reserves that capacity, then rescans and appends directly to `cleaned`. This removes the intermediate `source` vector.

The decoder still emits U+FFFD and advances one byte on every invalid or truncated sequence. Cleaning retains the existing order: discard NUL/U+FFFD/filtered controls, map configured whitespace to space, then add CJK spacing, otherwise retain the scalar. Lowercasing, final-sigma logic, decomposition, canonical ordering, accent filtering, added-token handling, and tensor construction were not changed.

## Validation results

- Python/C++ tokenizer parity suite: **11 tests passed**. Coverage includes valid UTF-8 widths 1–4, malformed and truncated byte sequences, bad leads followed by valid ASCII, controls and whitespace, empty/all-removed inputs, BMP and supplementary CJK, accents/combining marks, Hangul, sigma, added-token boundaries, max-length ASCII/CJK inputs, and 4,097-byte rejection. Assertions compare exact input IDs, attention masks, active IDs, and `basic_tokens` where applicable.
- Studio tokenizer suite: **3 tests passed** (`vitest run --run src/test/tokenizer.test.ts`).
- Memory-profiler accounting regression: **1 test passed**. Its run compiled the C++ harness with C++11, `-Wall -Wextra -Werror -pedantic`; instrumentation self-check passed.
- Tokenizer-only allocation profiler: **3 repetitions**, with identical measured values across repetitions. The profiler's instrumentation self-test passed.
- Existing Greek final-sigma discrepancy remains unchanged: C++ contextual lowercasing can produce U+03C2 where the pinned Python tokenizer produces U+03C3. This was not hidden by changing Python fixtures; the test preserves a separate assertion for the existing C++ behavior.

## Before/after tokenizer-only allocation measurements

All values are host measurements from the same MinGW GCC 6.3.0 profiler and inputs. Allocation counts/bytes cover intercepted C++ `operator new` payload over the tokenizer epoch, not allocator metadata, direct C allocation APIs, process-wide heap, or ESP-IDF memory. “Gross” is requested payload summed over allocations; “peak live” is the largest simultaneous live intercepted payload.

| Input case | Before allocations | After allocations | Before gross bytes | After gross bytes | Before peak live | After peak live | Before largest request | After largest request |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Short request | 43 | 36 | 4,010 | 3,470 | 2,135 | 2,135 | 768 | 768 |
| 4,096-byte ASCII (`"a "` × 2,048) | 132 | 119 | 100,282 | 67,486 | 69,737 | 53,321 | 16,416 | 16,416 |
| 4,096-byte CJK-heavy input | 228 | 214 | 106,334 | 67,866 | 67,113 | 53,321 | 21,984 | 16,416 |
| 4,096-byte all-removed input | 22 | 8 | 58,998 | 9,818 | 36,969 | 8,234 | 16,416 | 4,097 |

Measured reductions:

- Short: 540 gross bytes and 7 allocations; peak and largest request unchanged.
- Maximum ASCII: 32,796 gross bytes, 16,416 peak-live bytes, and 13 allocations.
- CJK-heavy: 38,468 gross bytes, 13,792 peak-live bytes, 14 allocations, and 5,568 largest-request bytes.
- All removed: 49,180 gross bytes, 28,735 peak-live bytes, 14 allocations, and 12,319 largest-request bytes.

The repeated profiler runs were identical for these metrics. These are measured host-side values; no ESP32-S3 memory saving or target behavior is inferred from them.

## Files changed

- `SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp`
- `SLM/experiments/experiment_3d_6_revision/embedded_core/tests/test_wordpiece_tokenizer_parity.py`
- `SLM/experiments/experiment_3d_6_revision/embedded_core/tests/memory_profile_runner.cpp`
- `SLM/experiments/experiment_3d_6_revision/embedded_core/tools/profile_memory.py`
- `SLM/experiments/experiment_3d_6_revision/embedded_core/tests/test_memory_profiler.py`
- `SLM/experiments/experiment_3d_6_revision/embedded_core/utf8_cleaning_memory_implementation_report.md`

No unrelated working-tree changes were included in this task.
