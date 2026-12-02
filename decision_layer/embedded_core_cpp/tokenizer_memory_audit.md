# Experiment 3D.6 tokenizer memory audit

**Date:** 2026-11-10  
**Scope:** Read-only host-side review. No source files were changed; this report is the only project file created.

## Finding: the 49,152-byte allocation

The 49,152-byte request is attributable with high confidence to the temporary std::vector<std::string> named tokens in basicTokenize. The memory profile runner builds its maximum input by appending “a ” 2,048 times, exactly 4,096 bytes ([memory_profile_runner.cpp:135](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/tests/memory_profile_runner.cpp:135)). This yields 2,048 ordinary one-character basic tokens.

basicTokenize appends each token to its vector and returns the entire vector ([wordpiece_tokenizer.cpp:236](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp:236), [wordpiece_tokenizer.cpp:242](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp:242), [wordpiece_tokenizer.cpp:249](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp:249)). On the profiled MinGW/GCC ABI, a separate same-toolchain check measured sizeof(std::string)=24 bytes and a vector capacity of 2,048 after 2,048 pushes. Its element storage is therefore 2,048 × 24 = 49,152 bytes. This matches the largest intercepted allocation reported for the maximum-input full pipeline.

The full vector is built before tokenize starts the WordPiece loop ([wordpiece_tokenizer.cpp:363](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp:363)). WordPiece truncation stops consumption after the 96-position sequence fills ([wordpiece_tokenizer.cpp:364](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp:364), [wordpiece_tokenizer.cpp:368](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp:368), [wordpiece_tokenizer.cpp:372](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp:372)). Thus the allocation stages thousands of strings that will never be consumed. The character contents “a” fit in each string’s small-object storage on this ABI; the 49,152 bytes are the array of 2,048 string objects.

**Attribution limit:** the existing profiler records the largest size and histogram, not the allocation call site or stack. The match between the observed 49,152-byte request, verified ABI size/capacity, input token count, and source path is strong code-and-size attribution, but not a captured allocation stack. A call-site-aware build would make it direct.

## Measured data

The profiler reports a stage aggregate and size bins for the warmed short input. For maximum input it reports the complete synthetic pipeline, not a tokenizer-only stage. It does not output an event-by-event allocation ledger.

| Scope | Calls | Gross requested / freed payload | Peak live payload | Largest request |
|---|---:|---:|---:|---:|
| Short input tokenizer stage | 54 / 50 | 5,034 / 2,986 B | 2,135 B | 768 B |
| 4,096-byte maximum, full pipeline | 463 / 457 | 271,298 / 265,539 B | 94,253 B | 49,152 B |

Short tokenizer allocation bins for requested payload sizes ≤16, 17–32, 33–64, 65–128, 129–256, 257–512, 513–1,024, 1,025–4,096 and >4,096 bytes were 26, 7, 6, 4, 7, 2, 2, 0 and 0. The maximum full-pipeline histogram had 12 allocations above 4,096 bytes, but those cannot be attributed by stage from current output.

The max test is “a ” repeated 2,048 times. The separate 4,096-byte boundary test uses spaces, which accepts the byte limit but does not exercise the many-basic-token allocation path ([test_wordpiece_tokenizer_parity.py:204](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/tests/test_wordpiece_tokenizer_parity.py:204)).

## Dynamic allocation inventory and lifetime

Capacities below are exact only where the source requests an explicit capacity or the same-ABI vector probe verified the capacity. The profiler does not record capacities inside the tokenizer; geometric-growth capacities for other vectors are not asserted here.

| Path | Owning storage and evidence | Lifetime / peak behavior |
|---|---|---|
| UTF-8 decode | decodeUtf8 returns a vector<uint32_t> grown by push_back ([wordpiece_tokenizer.cpp:70](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp:70)). | Whole segment decode in normalize; another decode for non-direct WordPiece words. The max ASCII segment yields 4,096 codepoints before normalization. |
| Added-token splitting | splitAddedTokens owns vector<InputSegment>; ordinary text is copied with substr ([wordpiece_tokenizer.cpp:281](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp:281), [wordpiece_tokenizer.cpp:301](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp:301)). | For the no-special-token max input, one segment owns a copy of the full 4,096-byte text. Embedded added tokens create more segments and substrings. |
| Normalization | Separate source, cleaned, lowered, NFD and filtered result vectors. cleaned reserves source.size()+8; lowered reserves cleaned.size(); NFD reserves lowered.size()+8; result reserves nfd.size() ([wordpiece_tokenizer.cpp:176](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp:176), [wordpiece_tokenizer.cpp:179](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp:179), [wordpiece_tokenizer.cpp:196](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp:196), [wordpiece_tokenizer.cpp:209](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp:209), [wordpiece_tokenizer.cpp:223](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp:223)). | Earlier stages remain alive as later vectors are constructed. They overlap with basic tokenization because the normalized temporary remains alive during the call. CJK spacing and Unicode case/decomposition can expand codepoint counts. |
| Basic tokenization | vector<string> tokens, vector<uint32_t> current, and a temporary one-element codepoint vector for each punctuation mark ([wordpiece_tokenizer.cpp:236](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp:236), [wordpiece_tokenizer.cpp:239](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp:239), [wordpiece_tokenizer.cpp:246](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp:246)). encode builds strings by push_back ([wordpiece_tokenizer.cpp:232](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp:232)). | tokens holds all basic tokens before truncation. The maximum stress case reaches capacity 2,048 and 49,152 B for token objects on the measured host. Long token strings may also allocate character storage. |
| WordPiece | Direct hit returns a one-element vector<int32_t>; misses allocate a decoded char vector, growing IDs, and construct candidate piece strings during greedy search ([wordpiece_tokenizer.cpp:253](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp:253), [wordpiece_tokenizer.cpp:269](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp:269)). | For “a”, direct lookup avoids char/piece scratch, though each consumed word still gets a one-element piece vector. Split/unknown words can allocate repeatedly. |
| Returned TokenizedInput | active_token_ids and basic_tokens grow during processing; input_ids and attention_mask are assigned 96 entries each ([wordpiece_tokenizer.hpp:39](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.hpp:39), [wordpiece_tokenizer.cpp:352](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp:352), [wordpiece_tokenizer.cpp:376](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp:376)). | These vectors persist in the returned object. basic_tokens is appended before the truncation check, so it includes the word that triggers truncation but not subsequent words. |

The maximum-input lifetime sequence is: copy ordinary segment; decode and build normalization vectors; retain the normalized result as the argument to basicTokenize; build all 2,048 strings; consume only enough words for the sequence; destroy the full basic-token vector and temporaries; return capped IDs, mask and consumed diagnostic tokens. The 94,253-byte reported peak belongs to the complete pipeline and cannot be assigned precisely to tokenizer overlap.

## Existing tests and parity

The tokenizer suite compiles C++11 and checks 26 shared golden cases against Python for active IDs, padded IDs, masks and lengths ([test_wordpiece_tokenizer_parity.py:105](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/tests/test_wordpiece_tokenizer_parity.py:105), [test_wordpiece_tokenizer_parity.py:141](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/tests/test_wordpiece_tokenizer_parity.py:141)). Those cases cover English, accents, CJK, controls, unknowns, compound and empty input, truncation boundaries, 99/100/101-character words, literal added tokens, embedded/repeated specials, punctuation and Unicode adjacent to a special token. They also check all 30,522 vocabulary entries and the 4,096/4,097 byte boundary ([test_wordpiece_tokenizer_parity.py:122](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/tests/test_wordpiece_tokenizer_parity.py:122), [test_wordpiece_tokenizer_parity.py:203](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/tests/test_wordpiece_tokenizer_parity.py:203)). The runner reports token IDs and masks, not allocation sizes, internal capacities or all basic_tokens diagnostics ([tokenizer_parity_runner.cpp:80](/D:/HAVELLS-PROJ/SLM/experiments/experiment_3d_6_revision/embedded_core/tests/tokenizer_parity_runner.cpp:80)). Existing tests do not combine the max byte length with 2,048 short tokens.

## Minimal optimization recommendation

Change basicTokenize to emit each token to the existing WordPiece/output logic as it is found, instead of returning a vector containing every basic token. Stop emission when the existing truncation condition becomes true. Preserve normalization, punctuation boundaries, added-token split behavior, token order, basic_tokens append timing, and handling of the token that triggers truncation.

Expected host benefit for “a ” × 2,048: remove the 49,152-byte vector of 2,048 std::string objects and avoid constructing tokens beyond those consumed by the 96-position sequence. This does not eliminate normalization vectors, the ordinary-segment substring, per-wordpiece one-element vectors, or returned result storage. A caller-owned workspace for normalization buffers is a separate, broader API change.

Risk is output ordering and diagnostics: the current loop appends basic_tokens before checking whether there is room for that word’s pieces. Streaming must preserve that ordering and match Python/C++ output exactly for Unicode normalization, punctuation, added tokens, unknown words, overlong words and truncation boundaries.

### Regression coverage required

- Add a max-length fixture containing “a ” × 2,048 and assert exact Python/C++ IDs, mask, active length and error.
- Expose basic_tokens in the test runner and compare its consumed prefix, including the token that triggers truncation.
- Retain all existing shared tokenizer and Studio/browser parity tests unchanged.
- Add tokenizer-only short and max-many-token allocation epochs. Record largest allocation and peak live payload; confirm the 49,152-byte request is absent after streaming.
- Include truncation boundaries with multi-piece and unknown words, punctuation, embedded/repeated special tokens, CJK, accents, controls, malformed UTF-8, empty input and >100-character words.

## Instrumentation needed for direct proof

Current linker wrappers report C++ operator-new/delete counts, requested-byte histogram, largest request and epoch peak. They do not record call stacks, allocation event sequence, type, function, or vector/string capacity. The max measurement is full-pipeline, not tokenizer-only. Direct C allocation APIs and allocator metadata are also outside scope.

A dedicated temporary diagnostic build should capture allocation return addresses and symbolize them, profile tokenizer-only epochs for short and max-many-token inputs, and log size/capacity at the end of decodeUtf8, every normalization stage, splitAddedTokens, basicTokenize and WordPiece. This can be done in a temporary instrumented copy without changing the checked-in implementation. It is required to directly prove per-object allocation sizes and tokenizer-only peak live storage.

## Exact files inspected

- SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp
- SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.hpp
- SLM/experiments/experiment_3d_6_revision/embedded_core/tests/allocation_tracker.hpp
- SLM/experiments/experiment_3d_6_revision/embedded_core/tests/memory_profile_runner.cpp
- SLM/experiments/experiment_3d_6_revision/embedded_core/tools/profile_memory.py
- SLM/experiments/experiment_3d_6_revision/embedded_core/tests/test_memory_profiler.py
- SLM/experiments/experiment_3d_6_revision/embedded_core/tests/test_wordpiece_tokenizer_parity.py
- SLM/experiments/experiment_3d_6_revision/embedded_core/tests/tokenizer_parity_runner.cpp
- SLM/experiments/experiment_3d_6_revision/embedded_core/memory_refactor_report.md
- esp32_ai_studio/src/test/fixtures/tokenizer_parity_golden.json
- SLM/experiments/experiment_3d_4/tokenizer/tokenizer.json

## Implementation follow-up (2026-11-11)

The proposed streaming change is now implemented in C++: basic tokens are emitted directly to WordPiece processing, and emission stops at the same truncation point. The Python/C++ regression for the maximum many-short-token request verifies exact input IDs, mask, active IDs, and the first 95 basic tokens against the configured Python normalizer/pre-tokenizer. The prior recommendation to remove the full basic-token vector is completed.

### Host measurements before and after

The before measurements were collected with the same profiler after adding a tokenizer-only maximum-input epoch but before changing the tokenizer implementation. The after measurement used that same harness and input. The profiler ran three independent processes after the change; all reported counters were identical. Values count intercepted C++ allocation payload, not total process heap.

| Scope | Metric | Before | After |
|---|---|---:|---:|
| Short warmed tokenizer | allocations / deallocations | 54 / 50 | 44 / 40 |
| Short warmed tokenizer | gross requested bytes | 5,034 B | 4,226 B |
| Short warmed tokenizer | peak live / largest request | 2,135 B / 768 B | 2,135 B / 768 B |
| 4,096-byte tokenizer only | allocations / deallocations | 146 / 142 | 133 / 129 |
| 4,096-byte tokenizer only | gross requested bytes | 214,950 B | 116,666 B |
| 4,096-byte tokenizer only | peak live / largest request | 94,253 B / 49,152 B | 86,121 B / 16,416 B |
| 4,096-byte full synthetic pipeline | gross requested bytes | 271,298 B | 173,014 B |
| 4,096-byte full synthetic pipeline | peak live / largest request | 94,253 B / 49,152 B | 86,121 B / 16,416 B |

The tokenizer-only largest request fell by 32,736 B; tokenizer-only gross requested payload fell by 98,284 B; peak live intercepted payload fell by 8,132 B. The 49,152-byte request is absent after streaming. The new largest request, 16,416 B, is consistent with one explicitly reserved Unicode codepoint buffer of 4,104 × 4 bytes in normalization; the profiler does not directly label that allocation's call site.

Validation on this host: all 9 tests in test_wordpiece_tokenizer_parity.py passed, including the new 4,096-byte request test; the allocation-profiler consistency test passed; profile_memory.py --repetitions 3 passed with identical min/max values; the profiler compiled the pipeline with C++11, -Wall, -Wextra, -Werror and -pedantic. No ESP-IDF or hardware measurement was made.

The memory lifecycle is improved, but Unicode normalization and other tokenizer scratch vectors remain dynamically allocated. The measurements also remain limited to wrapped C++ allocation operators and the MinGW host ABI.
