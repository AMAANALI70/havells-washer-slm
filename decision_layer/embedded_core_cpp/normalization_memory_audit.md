# Unicode normalization memory audit

**Date:** 2026-11-11  
**Scope:** Read-only analysis of UTF-8 decoding, Unicode normalization and UTF-8 encoding in the embedded C++ tokenizer. No source files were modified.

## Summary

For one ordinary text segment, normalize currently materializes five codepoint vectors: decoded source, cleaned text, lowercased text, recursively decomposed and canonically ordered text, and the accent-filtered result. These vectors overlap substantially: the previous stage stays live while the next stage is built. The returned normalized vector then remains live while basic tokens are streamed and WordPiece processing runs.

The current warmed MinGW profile after streaming basic-token processing reports, for the maximum 4,096-byte input, tokenizer-only **86,121 B peak live intercepted payload**, **116,666 B gross payload**, and **16,416 B largest request**. These figures include all tokenizer allocations and do not identify normalization buffers individually. On the prior implementation, the 49,152 B basic-token vector raised the peak to 94,253 B. The largest remaining 16,416 B request is consistent with a reserved 4,104-element uint32_t buffer, but the allocation tracker has no call-site attribution; this is not a verified assignment to a particular normalization vector.

The safest minimal normalization change is to filter combining marks in place in the completed NFD vector, compacting retained codepoints toward its beginning and then resizing. This removes the separate result vector while preserving order. More aggressive reuse across cleaning, casing and decomposition can save additional memory, but expansion and final-sigma context make naive in-place rewriting unsafe.

## Exact code paths and vector behavior

### UTF-8 decoding

[decodeUtf8](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp:70) creates an empty vector<uint32_t> and appends one decoded scalar for each input codepoint at line 96. It does not reserve capacity. Therefore it follows the STL growth policy, may allocate repeatedly, and can temporarily have both old and new storage live during reallocation. For valid UTF-8, the number of codepoints is no greater than the input byte count. For a 4,096-byte all-ASCII segment it appends 4,096 elements. Invalid byte sequences produce U+FFFD entries, which normalize later removes; the decoder still records each replacement.

Returning the vector by value ordinarily transfers its allocation through NRVO or the vector move constructor under this C++11 build. If copy elision does not occur, the move is still expected for this standard vector; the ABI/compiler measurement should be retained when assessing embedded builds.

### Normalization vectors

[normalize](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp:176) retains these buffers:

| Buffer | Creation and capacity rule | Transformation |
|---|---|---|
| source | Returned from decodeUtf8; no reserve in decodeUtf8, so geometric growth. | UTF-8 scalars including replacement scalars. |
| cleaned | reserve(source.size()+8) at line 179. Actual capacity is implementation-defined but at least the request. | Removes NUL, replacement and selected controls; maps whitespace to ASCII space; expands each recognized Chinese scalar to space + scalar + space at lines 180–193. |
| lowered | reserve(cleaned.size()) at line 196. | Applies context-sensitive final sigma and Unicode lowercase data; an entry can append multiple codepoints at lines 197–206. |
| nfd | reserve(lowered.size()+8) at line 209. | Recursively expands canonical decompositions and Hangul through decomposeCanonical at lines 124–141; then canonically reorders combining marks in place at lines 211–221. |
| result | reserve(nfd.size()) at line 223. | Copies only codepoints outside the Mn ranges at lines 224–226; returned by normalize at line 227. |

The reserve calls prevent repeated allocation only when their estimates cover the transformed output. They are not generally exact capacity observations. In particular, +8 is not a general upper bound for CJK expansion or canonical decomposition, and reserve(cleaned.size()) is not an upper bound for multi-codepoint lowercase mappings. Those vectors may grow after reserve. result cannot grow beyond nfd.size() because it only filters, so its reserve is sufficient.

The scalar nfdIndex in decomposeCanonical is computed before the Hangul range check; unsigned underflow for non-Hangul codepoints is defined and unused on that branch. The recursive function does not create vectors itself: it appends leaves or Hangul components to the shared nfd vector. Its recursion consumes stack, while any dynamic allocation is caused by nfd growth.

### UTF-8 encoding

[appendUtf8](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp:102) appends 1–4 bytes to a caller-owned std::string. It owns no separate buffer itself, but push_back can grow the string. It is called by [encode](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp:230), which creates a fresh empty string and does not reserve a byte count. The strings generated by normalization-adjacent tokenization and WordPiece candidate construction can therefore allocate or reallocate for non-SSO tokens. This contributes to allocation count and may overlap normalized vectors, but it is not the 16,416-byte codepoint-buffer-sized request in the maximum stress profile.

## Lifetime overlap and peak

Within normalize, source remains live while cleaned is built; source and cleaned remain live while lowered is built; those three remain live while nfd is decomposed and reordered; then all four remain live while result is filled. At the return boundary, source, cleaned, lowered and nfd are destroyed while result survives as the normalized value. That returned value is passed directly into basicTokenize and stays alive for the duration of token emission and WordPiece processing.

Thus the greatest normalization-only overlap is during result construction, when all five vectors are simultaneously present. During NFD construction, vector growth can momentarily overlap the old and replacement allocations for nfd as well. Combining-mark ordering uses swaps in the already allocated nfd buffer and adds no heap buffer. After normalization returns, the reduced set (result plus tokenization/output temporaries) overlaps instead.

### Measured values versus code-derived sizes

Measured values are from the existing MinGW GCC 6.3.0 linker-wrapped operator new profiler, after the basic-token streaming change:

| Measurement | Value | Scope |
|---|---:|---|
| Short warmed tokenizer: calls / gross payload | 44 / 4,226 B | Whole tokenizer stage |
| Short warmed tokenizer: peak live / largest request | 2,135 / 768 B | Whole tokenizer stage |
| 4,096-byte tokenizer: calls / gross payload | 133 / 116,666 B | Whole tokenizer stage |
| 4,096-byte tokenizer: peak live / largest request | 86,121 / 16,416 B | Whole tokenizer stage |

The 4,096-byte profile input is “a ” repeated 2,048 times ([memory_profile_runner.cpp:136](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/tests/memory_profile_runner.cpp:136)). The tracker measures requested C++ allocation payload; it does not intercept direct C allocation APIs or report allocator overhead, per-buffer size, allocation call site, or vector capacity. The profile runner records the tokenizer-only epoch at [memory_profile_runner.cpp:184](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/tests/memory_profile_runner.cpp:184).

Code-derived, not directly capacity-instrumented, for a 4,096-byte ASCII segment:

- decodeUtf8 appends 4,096 uint32_t values. A capacity of 4,096 would request 16,384 B, but the current profiler does not confirm this vector's exact capacity or call site.
- cleaned requests reserve for source count + 8, or 4,104 uint32_t elements (16,416 B if capacity equals the request).
- lowered requests reserve for cleaned size, nominally 4,096 elements (16,384 B if capacity equals the request).
- nfd requests reserve for lowered size + 8, nominally 4,104 elements (16,416 B if capacity equals the request), before any decomposition-driven growth.
- result requests reserve for nfd size, nominally 4,096 elements (16,384 B if capacity equals the request).

These arithmetic values explain why several buffers can contribute tens of kilobytes at the same time, but they are not a measured per-object allocation trace. Exact capacities depend on the path and STL. For Unicode inputs, codepoint counts and expansion can differ: Chinese spacing can triple an input scalar; lowercase mappings and recursive canonical decomposition can expand it; accent removal then shrinks it.

## Reuse and in-place safety

### Minimal safe change: compact NFD in place

The final result loop only removes codepoints and preserves the order of all retained values. It can safely use a write index no greater than the current read index, assign retained values into nfd[write], increment write, then resize nfd to write and return it. This stable compaction does not overwrite unread entries and does not change canonical order. It removes result's allocation and the overlap of result with all four earlier normalization buffers. It also avoids copying retained codepoints.

Expected benefit: one vector allocation avoided per ordinary normalized segment, and a simultaneous buffer of up to nfd.size() × sizeof(uint32_t) bytes removed at the normalization peak. For the ASCII 4,096-byte profile, if nfd capacity is 4,104, this would be about 16,416 requested bytes of peak-overlap reduction. That byte figure is an estimate from reserve arithmetic, not a measurement; the result buffer might otherwise have a different capacity. The returned vector can keep the larger NFD capacity, but current result already reserves the full NFD size, so its peak retained capacity should be comparable.

### Broader buffer reuse

- Decode directly into the cleaned buffer to remove source: safe if the UTF-8 decoder writes sequentially to a distinct output vector and clean-text handling occurs as each scalar is decoded. This removes one full decoded-codepoint buffer. It changes function boundaries and requires parity coverage for malformed UTF-8, control removal, whitespace and CJK.
- Reuse a caller-owned pair of vectors across normalize calls: source/cleaned/lowered/nfd scratch can retain capacities across requests. This reduces repeated allocation churn but requires a new workspace API and explicit ownership/concurrency rules. It does not by itself reduce one-call peak unless buffers are also reused across stages.
- Reserve exact codepoint output sizes using a count pass: can reduce geometric growth but costs an additional decode/normalization scan. An upper-bound reserve can itself inflate memory for multibyte input.
- Reserve encoded byte count in encode before appendUtf8: avoids repeated std::string growth for long tokens. This affects token-string allocation behavior, not the principal vector overlap.

### Unsafe or risky in-place operations

- Cleaning is not always size-preserving: CJK expansion writes three codepoints for one input, so naive forward replacement can overwrite unread source.
- Lowercasing can emit multiple codepoints and final-sigma selection reads preceding/following cased context from the original cleaned sequence ([isFinalSigma](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp:146)). Mutating that source during the scan can change later context decisions.
- Canonical decomposition recursively expands input. Naive forward writes into the same vector can overwrite unprocessed scalars. A backward expansion scheme would need a proven maximum recursive expansion bound and correctly preserve per-scalar decomposition order.
- Canonical combining-class reordering is already in place and safe after the full decomposed sequence exists; the insertion/swap loop moves a mark left only across preceding marks with greater nonzero class, preserving stable order for equal classes.
- Combining mark filtering is deletion-only and safe as stable in-place compaction.

## Existing parity coverage and required regression tests

The current parity suite uses the configured tokenizer asset and shared Python/C++ fixtures. It verifies exact IDs, masks and active lengths, including accent handling, CJK, controls, unknowns, empty input, punctuation, special tokens, truncation edges, and 99/100/101-character word boundaries ([test_wordpiece_tokenizer_parity.py:105](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/tests/test_wordpiece_tokenizer_parity.py:105), [test_wordpiece_tokenizer_parity.py:141](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/tests/test_wordpiece_tokenizer_parity.py:141)). The current maximum many-short-token regression compares a 4,096-byte “a ” × 2,048 input and its consumed basic-token prefix against Python ([test_wordpiece_tokenizer_parity.py:161](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/tests/test_wordpiece_tokenizer_parity.py:161)). The byte-limit boundary test separately checks 4,096 spaces and rejects 4,097 bytes ([test_wordpiece_tokenizer_parity.py:241](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/tests/test_wordpiece_tokenizer_parity.py:241)).

Any normalization-buffer change should retain those tests and add targeted vectors where each stage expands or shrinks:

- repeated precomposed accented characters (NFD expansion followed by Mn removal);
- canonical decomposition with multiple combining marks requiring reordering, including equal combining classes;
- Hangul syllables with and without trailing jamo;
- CJK at the maximum byte limit (cleaned-text 1-to-3 expansion);
- Unicode lowercase expansions and Greek capital sigma with final/non-final contexts;
- malformed UTF-8, NUL, control and whitespace handling;
- mixed added-token boundaries and punctuation near truncation;
- the existing 4,096-byte “a ” × 2,048 case, asserting exact IDs, mask, active IDs and basic_tokens.

Use Python output from the pinned tokenizer as the oracle; do not update expected fixtures to accommodate a C++ implementation. Add a tokenizer-only allocation sample for each targeted expansion case if a memory claim is made, since the current general profiler only reports aggregate sizes and largest request.

## Exact files inspected

- SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp
- SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.hpp
- SLM/experiments/experiment_3d_6_revision/embedded_core/tests/test_wordpiece_tokenizer_parity.py
- SLM/experiments/experiment_3d_6_revision/embedded_core/tests/memory_profile_runner.cpp
- SLM/experiments/experiment_3d_6_revision/embedded_core/tests/allocation_tracker.hpp
- SLM/experiments/experiment_3d_6_revision/embedded_core/tools/profile_memory.py
- SLM/experiments/experiment_3d_6_revision/embedded_core/tokenizer_memory_audit.md
- SLM/experiments/experiment_3d_4/tokenizer/tokenizer.json
- esp32_ai_studio/src/test/fixtures/tokenizer_parity_golden.json

## In-place accent-filter implementation follow-up (2026-11-11)

The final Mn-filter pass now compacts retained codepoints in the existing nfd vector with read/write indices, resizes nfd to the retained length, and returns it. No decoding, cleaning, lowercasing, final-sigma, decomposition, ordering, table, fixture or tensor-contract code was changed. The separate result vector and its reserve/copy pass are gone.

### Allocation comparison

The “before” sample is the three-run profile immediately before this one-stage edit; the “after” sample is three fresh processes after it. All three samples in each group were identical. These remain MinGW GCC 6.3.0 requested C++ allocation-payload measurements from the tokenizer-only profile epoch.

| Input/profile | Metric | Before | After | Change |
|---|---|---:|---:|---:|
| Short warmed tokenizer | allocations / deallocations | 44 / 40 | 43 / 39 | −1 / −1 |
| Short warmed tokenizer | gross requested / freed | 4,226 / 2,178 B | 4,010 / 1,962 B | −216 / −216 B |
| Short warmed tokenizer | peak live / largest request | 2,135 / 768 B | 2,135 / 768 B | unchanged |
| 4,096-byte tokenizer | allocations / deallocations | 133 / 129 | 132 / 128 | −1 / −1 |
| 4,096-byte tokenizer | gross requested / freed | 116,666 / 111,034 B | 100,282 / 94,650 B | −16,384 / −16,384 B |
| 4,096-byte tokenizer | peak live / largest request | 86,121 / 16,416 B | 69,737 / 16,416 B | peak −16,384 B; largest unchanged |

This demonstrates the expected benefit: one allocation disappears in both samples, gross requested bytes decrease, and maximum-input peak live payload falls by exactly 16,384 B. The largest request stays 16,416 B, consistent with the normalization scratch reserves; no claim is made that every remaining request has been attributed to a particular vector. Short-input peak does not improve because another overlapping allocation remains the peak.

### Focused validation

All 10 tests in test_wordpiece_tokenizer_parity.py passed, including the shared corpus, 4,096-byte many-short-token case with exact IDs/mask/active IDs/basic_tokens, added-token coverage, accented input, multiple combining marks, a retained-mark canonical-reordering case, precomposed/decomposed Hangul, CJK, Greek sigma and malformed UTF-8. The canonical-reordering case uses two non-Mn combining marks with distinct nonzero canonical classes, so both survive the filter and the normalized basic-token spelling observes their reordered order. Studio tokenizer Vitest also passed: 1 test file, 3 tests.

The Greek final-sigma C++ behavior is checked against the existing C++ output, not Python parity: the pinned Python tokenizer maps capital sigma to ordinary sigma in this context, while this C++ implementation applies its existing final-sigma rule. The normalization-memory edit leaves that behavior unchanged. No Python fixture was altered.

The linker-wrapped profiler passed --repetitions 3 with identical values across runs and its allocation self-test passed each run. It compiles the pipeline with C++11, -Wall, -Wextra, -Werror and -pedantic. No hardware or ESP-IDF test was performed.
