# UTF-8 decoding and cleaning memory audit

**Date:** 2026-11-11  
**Scope:** Read-only review of UTF-8 decoding and the initial cleaning stage in the embedded C++ tokenizer. No source files were modified.

## Summary

normalize currently decodes an ordinary text segment into a temporary source vector, then copies and sometimes expands its scalars into cleaned. source remains alive through lowercasing, canonical decomposition, ordering and accent filtering, despite having no use after the cleaning loop. It overlaps with cleaned, lowered and nfd.

The current host profiler does not attribute allocations to individual vectors. After the prior tokenizer optimizations it measured 43 allocations / 4,010 B gross / 2,135 B peak / 768 B largest for the short tokenizer sample, and 132 / 100,282 B / 69,737 B / 16,416 B for the maximum tokenizer-only sample. These are whole-tokenizer C++ allocation-payload measurements.

Fusing decoding with cleaning can remove source and its vector growth. The safest design shares one scalar decoder between the existing vector-returning decode path and a cleaning sink. A sizing pass can count cleaned scalars, then reserve cleaned exactly and decode again directly into it. Savings below are estimates until measured with the same profiler.

## Current behavior

### UTF-8 decoding

[decodeUtf8](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp:70) starts each byte position with replacement scalar U+FFFD and width one. It accepts valid 2-byte sequences at [line 77](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp:77), valid 3-byte sequences with overlong and surrogate exclusions at [line 80](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp:80), and valid 4-byte sequences with overlong and maximum-scalar exclusions at [line 87](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp:87). On failure, width remains one: the current byte becomes U+FFFD and the next byte is reconsidered. Each decoded scalar is appended at [line 96](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp:96). The vector has no reserve call and follows the STL growth policy.

normalize stores the returned vector as source at [wordpiece_tokenizer.cpp:177](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp:177). decodeUtf8 is also used by WordPiece on non-direct-hit words at [wordpiece_tokenizer.cpp:253](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp:253); fusion must retain that decoder path or share its scalar primitive.

### Cleaning

The cleaning loop reserves source.size()+8 in cleaned ([wordpiece_tokenizer.cpp:178](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp:178), [wordpiece_tokenizer.cpp:179](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp:179)) and applies these operations in order:

1. Remove NUL, U+FFFD, and controls except tab, LF and CR ([line 182](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp:182)).
2. Convert configured whitespace to ASCII space ([line 184](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp:184)).
3. Expand each configured CJK scalar to space, scalar, space ([line 186](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp:186)).
4. Copy other retained scalars unchanged ([line 190](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp:190)).

Invalid UTF-8 replacements and a valid literal U+FFFD are both removed by the same predicate. An invalid lead byte must not consume a following ASCII byte. Tab/LF/CR pass the control filter and then become spaces via the whitespace rule.

## Source-vector lifetime and cost

source is a function-scope const vector and survives until normalize returns. It overlaps construction of cleaned, lowered and nfd. For the 4,096-byte all-ASCII stress input, the decoder produces 4,096 codepoints. The source vector therefore needs at least 4,096 × sizeof(uint32_t) = 16,384 B of element storage. This is a lower-bound payload calculation, not a measured source allocation. The tracker does not identify its exact capacity or allocation site.

For the same input, cleaned requests reserve 4,104 elements, nominally 16,416 B if the STL capacity equals the request. source, cleaned, lowered and nfd allocations can overlap. The source's share of the peak is not independently measured.

The existing host profile, after prior streaming and in-place mark filtering, measures:

| Case | Allocations | Gross requested | Peak live | Largest request |
|---|---:|---:|---:|---:|
| Short tokenizer sample | 43 | 4,010 B | 2,135 B | 768 B |
| 4,096-byte tokenizer-only sample | 132 | 100,282 B | 69,737 B | 16,416 B |

These count wrapped C++ operator-new payload for the whole tokenizer epoch. They exclude direct C allocation APIs, allocator metadata and fragmentation, and do not identify the source buffer. The maximum input is “a ” repeated 2,048 times; the profiler builds it at [memory_profile_runner.cpp:136](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/tests/memory_profile_runner.cpp:136) and measures tokenizer-only at [line 184](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/tests/memory_profile_runner.cpp:184).

## Proposed fused design

Keep one canonical implementation of the byte-validation and advancement rules. Factor them into a C++11 scalar scanner that takes the UTF-8 input and byte offset and returns one scalar plus the number of bytes consumed. The existing decodeUtf8 can use this helper to build its vector for WordPiece callers.

For normalize, first scan the input without allocating a codepoint vector and count the cleaned output length. Use the same cleaning predicate for counting and emission: zero for removed values, one for ordinary retained values or whitespace, and three for CJK expansion. Reserve that exact number in cleaned. Scan again using the same scalar scanner and append the cleaned result directly. This removes source, avoids a pessimistic reserve based on UTF-8 byte length, and prevents cleaned from growing if counting and emission share the same rules.

The operation order must stay exactly the same. Finish constructing cleaned before lowercasing; isFinalSigma reads context on both sides in the completed cleaned vector ([wordpiece_tokenizer.cpp:146](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp:146)). Keep lowercase, decomposition, canonical ordering and accent filtering unchanged.

An alternative is one-pass decoding directly into a growing cleaned vector. It also removes source, but its growth policy may allocate repeatedly and temporarily overlap old/new cleaned storage. Reserving text.size() is a safe upper bound on cleaned scalar count under the current UTF-8/CJK rules, but can over-reserve up to several times for multibyte non-CJK input or all-removed input. Exact-count then emit costs an extra decode pass but gives a tighter allocation.

## Estimated benefits and risks

**Estimated, not measured:** for the maximum ASCII case, eliminating a source vector with at least 16,384 B of elements could lower peak live requested payload by about 16,384 B, all else equal. The source vector's growth allocations also disappear, so gross requested bytes should fall, but the exact reduction depends on STL growth and any replacement reservation policy. Short input should also avoid source-vector growth, but its exact contribution to the current aggregate is unknown.

The maximum CJK case differs: one CJK scalar expands to three cleaned scalars. A byte-count upper-bound reserve is safe but can be wasteful for other multibyte scripts. Exact counting avoids that memory tradeoff at the cost of a second scan. A count/emission logic mismatch could under-reserve and restore growth allocations.

Malformed-byte behavior is the main correctness risk. Preserve width-one replacement on every invalid byte, including a bad lead followed by a valid ASCII character. Apply cleaning predicates in the existing order. Share the scalar-decoding helper rather than maintaining separate validation rules. Do not stream directly into lowercasing, because it needs full cleaned context and final-sigma handling.

## Required parity cases

The tokenizer tests use the pinned BertNormalizer configuration, with clean_text and Chinese handling enabled ([tokenizer.json:67](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_4/tokenizer/tokenizer.json:67)). Existing Python/C++ tests compare exact IDs, attention masks, active IDs and basic-token diagnostics, including the 4,096-byte “a ” × 2,048 case ([test_wordpiece_tokenizer_parity.py:161](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/tests/test_wordpiece_tokenizer_parity.py:161)).

Required cases for a fused decoder/cleaner:

- Valid 1-, 2-, 3- and 4-byte UTF-8, mixed with ASCII.
- Invalid lead followed by ASCII, stray continuation bytes, C0/C1, F5–FF, overlong E0/F0 sequences, surrogate ED sequences, above-U+10FFFF F4 sequences, and truncated 2-, 3- and 4-byte sequences.
- Compare malformed raw bytes with Python input decoded using replacement behavior; verify replacement scalars are removed and following valid bytes survive.
- NUL, removable controls, tab/LF/CR, other whitespace, and leading, trailing and repeated whitespace.
- BMP and supplementary CJK ranges with adjacent letters and punctuation; compare token boundaries and basic_tokens.
- Accents, multiple combining marks, retained-mark canonical reordering, precomposed/decomposed Hangul, and Greek sigma contexts to confirm downstream input is unchanged.
- Empty/all-removed input, the max ASCII stress string, a 4,096-byte CJK-heavy string, and 4,097-byte rejection.
- Added-token literals adjacent to malformed bytes, Unicode and punctuation, to ensure only ordinary segments are cleaned.
- Exact active IDs, input IDs, attention masks and basic_tokens; no Python fixtures should be changed.

For allocation claims, profile tokenizer-only short, max ASCII, CJK-heavy and all-removed cases for at least three repetitions. Compare allocations, gross requested bytes, peak live payload and largest request. The existing profiler lacks per-call attribution, so claims should remain at whole-tokenizer scope.

## Existing Greek final-sigma discrepancy

The C++ implementation applies contextual final-sigma mapping in [wordpiece_tokenizer.cpp:146](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp:146) and [line 199](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp:199). At the end of a cased sequence it emits U+03C2. The pinned Python tokenizer maps capital sigma to U+03C3 in the tested context. Existing tests preserve the C++ behavior separately rather than changing Python fixtures. This is documented only; decoder/cleaner fusion must leave lowercasing and this discrepancy untouched.

## Exact files inspected

- SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp
- SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.hpp
- SLM/experiments/experiment_3d_6_revision/embedded_core/tests/test_wordpiece_tokenizer_parity.py
- SLM/experiments/experiment_3d_6_revision/embedded_core/tests/memory_profile_runner.cpp
- SLM/experiments/experiment_3d_6_revision/embedded_core/tests/allocation_tracker.hpp
- SLM/experiments/experiment_3d_6_revision/embedded_core/tools/profile_memory.py
- SLM/experiments/experiment_3d_6_revision/embedded_core/normalization_memory_audit.md
- SLM/experiments/experiment_3d_4/tokenizer/tokenizer.json
- esp32_ai_studio/src/test/fixtures/tokenizer_parity_golden.json
