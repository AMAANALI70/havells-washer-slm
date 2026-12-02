# Ordinary input-segment ownership memory audit

**Date:** 2026-11-11  
**Scope:** Read-only analysis of segment ownership in the current embedded tokenizer. The caller-owned `TokenizerWorkspace`, normalization, WordPiece behavior, fixtures, and firmware were not changed.

## Summary

Ordinary segments currently own `std::string` copies. In `splitAddedTokens()` (`wordpiece_tokenizer.cpp:356–393`), each non-empty ordinary span is created using `text.substr(cursor, length)` and copied into the `segments` vector. In C++11, the aggregate member can take the temporary string by move, but `segments.push_back(ordinary)` receives an lvalue and copies the `InputSegment`, including its string. For a 4,096-byte ordinary span on the profiled MinGW string implementation, this path is expected to request two separate 4,097-byte character buffers over the segment's construction lifecycle: one for the substring and another for the vector-held copy. The first is released after insertion; the second remains through segment processing.

The existing profiler observes a 4,097-byte largest request in the maximum ASCII, CJK-heavy, and all-removed cases, which matches a host `std::string` allocation for a 4,096-byte value plus its terminator. The profiler does not attach allocation callsites, so this size match alone does not prove which string produced each event. The source path does establish that both the temporary substring and the retained ordinary segment need owning storage today.

Replacing segment text with byte offsets and lengths can remove both segment string buffers while preserving the existing segment vector, iteration, matching, and output behavior. It cannot remove all 4,097-byte allocations for every possible input: a long single basic token is copied into `TokenizerWorkspace::encoded_token` and into the output-owned `basic_tokens` diagnostics. These are separate consumers and must remain correct. For the provided max-ASCII and CJK-heavy stress patterns, basic tokens are short and sequence truncation stops basic-token emission early, so the full-input segment copies are the large ordinary-span allocations.

## Current ownership and lifetime map

1. `tokenize(const std::string& text, ...)` borrows the caller's `text` for the full synchronous call (`wordpiece_tokenizer.cpp:465+`). The caller's string remains alive until the function returns.
2. `splitAddedTokens(text)` scans from byte cursor to byte cursor using `text.find(added.content, cursor)` (`:362–390`). It ignores entries marked normalized, selects the earliest match, and uses the longer content on a same-position tie.
3. Every non-empty ordinary span is materialized via `text.substr()` into `InputSegment::text` (`:356–383`). `InputSegment ordinary` is then passed as an lvalue to `segments.push_back(ordinary)`, which copies its string into vector storage. The local is destroyed at the end of the branch; the vector's string remains until `tokenize()` exits.
4. An added-token segment copies the static literal `next->content` into its own `std::string` (`:384–389`) and also uses lvalue `push_back`. The current special strings are short bracketed ASCII tokens (`bert_mini_vocab.inc:20201–20206`); they typically fit the host library's small-string storage, but that is library-specific.
5. `segments` stays alive for the whole `tokenize()` segment loop. For an ordinary segment, `normalize(segments[s].text, workspace)` reads the owning copy (`:494`). Normalized codepoints remain in the existing caller-owned workspace and `basicTokenize()` processes them synchronously.
6. For an added token, `result.basic_tokens.push_back(segments[s].text)` copies its literal into independently owned output diagnostics (`:487–492`). The added-token ID is appended separately to `active_token_ids`.
7. For an ordinary token, the workspace's `encoded_token` is passed to WordPiece and copied into `result.basic_tokens`; WordPiece uses other workspace strings and IDs. These output diagnostics and IDs must remain independently owned after return.

No segment string pointer currently escapes `tokenize()`. With the existing code, ownership is conservative but duplicates source bytes for ordinary segments.

## Proposed C++11 byte-range representation

Represent each segment with offsets and metadata, not an owning string:

```cpp
struct InputSegment {
  std::size_t offset;
  std::size_t length;
  int32_t added_token_id;
  bool is_added_token;
};
```

For an ordinary span, append `{cursor, ordinaryEnd - cursor, -1, false}` only when `ordinaryEnd > cursor`. For a matched added token, append `{nextAt, matchedLength, next->id, true}`. Advance `cursor` by the same matched length currently used. Keep the existing `std::vector<InputSegment>` and scanning/priority algorithm in the first implementation; this isolates ownership removal from any segment-container or matching optimization.

Consume the original source using a pointer and explicit byte length. C++11 has no standard `std::string_view`, so do not use it. Suitable internal signatures are `normalize(const char* bytes, std::size_t length, TokenizerWorkspace&)` and `decodeUtf8Scalar(const char* bytes, std::size_t length, std::size_t offset)`. Pass `text.c_str() + offset` and the stored range length (or `text.data() + offset` with the explicit length). The decoder must use the supplied length, never rely on a terminator. This preserves embedded NUL processing because bytes after NUL remain addressable and are filtered by the existing normalization logic.

The added-token consumer can copy directly from the source range into the output-owned string, e.g. `result.basic_tokens.emplace_back(text.data() + offset, length)`. This is still an intentional output copy; it avoids the intermediate segment-owned string and temporary substring. For ordinary segments, normalization reads the source range directly. No range or source pointer is returned, stored in `TokenizedInput`, or retained in the workspace.

## Added-token compatibility

The current matching semantics can remain byte-for-byte identical:

- Search each non-normalized configured added-token literal from the current byte cursor.
- Choose the lowest byte offset across all matches.
- If multiple literals match at that same offset, keep the current longest-literal tie-break.
- Emit a preceding ordinary segment only if it is non-empty.
- Emit the matched token with its exact source offset/length and existing ID.
- Continue searching from `match_offset + literal_byte_length`.
- If no further match exists, emit the remaining non-empty range.

Current configured added-token contents (`[PAD]`, `[UNK]`, `[CLS]`, `[SEP]`, `[MASK]`) are ASCII, so their byte matches cannot begin inside a valid multi-byte UTF-8 code unit: UTF-8 continuation and lead bytes are all non-ASCII. The existing code searches raw bytes, and the range design should preserve that rather than introducing Unicode-boundary heuristics. Malformed UTF-8 before or after a special token remains an ordinary range and is handled by the unchanged decoder/cleaner.

Empty input currently produces no segments. Empty ordinary spans between adjacent added tokens are omitted because of the `ordinaryEnd > cursor` check. Repeated or adjacent special tokens each produce one special segment, while no zero-length ordinary range is inserted. A range implementation should retain those exact rules. Special-token text in `basic_tokens` must be copied from the corresponding source range, including repeated occurrences, even though IDs are based on the configured match.

## Allocation and memory implications

### Source-derived expected savings

For one long ordinary span, the existing code creates a substring and then copies it into vector-held `InputSegment::text`. On the current 32-bit MinGW host, the profiler reports 4,097-byte requests for 4,096-byte strings. Removing both owning segment strings is expected to remove two such allocations per long ordinary segment and 8,194 bytes of gross requested payload for the single-span maximum case, subject to actual library allocation behavior and profiler attribution. If compiler/library construction elides or changes a specific temporary allocation, measured savings may differ.

The `InputSegment` vector allocation remains. The replacement entry contains offsets/length, ID and flag rather than a `std::string`; its element storage should be smaller, but vector capacity and exact object size depend on the ABI. Segment scanning complexity and the number of vector entries remain unchanged.

For the existing max-ASCII (`"a "` repeated 2,048 times), CJK-heavy, and all-removed cases, there is one ordinary source range. Avoiding its owning copies should remove the whole-input string allocations while leaving normalization workspace, output vectors, segment-vector storage, basic-token diagnostics and WordPiece scratch in place. Cold and warm workspace memory effects must be measured separately. Expected benefit is lower gross allocation and a lower peak while the segment strings overlap normalization. It does not reduce the retained normalization workspace capacity.

### Copies and allocations that remain

- `TokenizedInput::basic_tokens` must still own diagnostics. Each emitted ordinary token is copied from `workspace.encoded_token`; added-token literals are copied from the source range.
- `workspace.encoded_token` still grows to hold each basic token. A single long ordinary run can produce a large basic token before WordPiece applies the configured 100-character limit, so a 4,097-byte string allocation may remain for that case.
- The `std::vector<InputSegment>` backing allocation/growth remains in the proposed minimal change.
- `active_token_ids`, `input_ids`, `attention_mask`, and `basic_tokens` remain output-owned allocations.
- `decoded_chars`, `wordpiece_ids`, and candidate-piece scratch remain owned by `TokenizerWorkspace` and retain capacity.
- `TokenizedInput::basic_tokens` can itself allocate for a long diagnostic token; it cannot be redirected into workspace storage without changing output ownership.

Thus, the expected removal is specifically of the segment-copy allocation path. The 4,097-byte size is not a universal guarantee that no request of that size will remain after the change.

## Cold and warm effects

The latest workspace report measured cold maximum-ASCII at 25 allocations / 67,110 B gross / 58,949 B epoch peak / 16,416 B largest request, and warm maximum-ASCII at 21 / 17,922 B / 9,761 B / 4,097 B, with 49,220 B of reported workspace capacity retained. The 4,097-byte warm maximum request is consistent with the ordinary full-span segment copy, but is not callsite-attributed by the profiler.

Range-based segments should reduce cold and warm gross bytes because the source-span copies occur on every call. In warm cases, workspace scratch remains pre-existing and the newly reduced per-epoch peak must be reported together with retained workspace capacity and total-live peak. In cold cases, report scratch allocation and segment range allocation together. A range design does not itself reduce peak normalization vector capacity.

These are host profiler observations and code-derived expectations only. They do not establish ESP-IDF heap, fragmentation, internal-RAM, PSRAM, or ESP32-S3 savings.

## Correctness risks

- Off-by-one or wrong coordinate unit: offsets and lengths must be UTF-8 byte positions, not codepoint indices.
- Length/offset overflow or invalid range: although the input is capped at 4,096 bytes, validate `offset <= text.size()` and `length <= text.size() - offset` if ranges cross helper/API boundaries.
- Changed matching priority: preserve earliest match and longest-at-same-offset behavior, plus the `normalized` filter.
- Accidental empty ranges: preserve omission of empty ordinary ranges, especially empty input and adjacent specials.
- Incorrect special diagnostics: append the exact source substring to output-owned `basic_tokens`, not a view or reconstructed string with changed spelling.
- Lifetime violation: all range use must finish before `tokenize()` returns; never store source pointers in output or reusable workspace.
- Pointer/length UTF-8 conversion: both passes of normalization and every scalar decode must use the explicit length. Do not switch to NUL-terminated scanning; embedded NUL is filtered but does not terminate input.
- Unicode boundaries: preserve raw-byte matching and ensure matching ASCII specials cannot split valid UTF-8 sequences.
- Output lifetime: later workspace reuse must not alter `basic_tokens`, IDs, masks or active IDs.
- `basicTokenize()` may produce a large diagnostic token even when WordPiece later returns `[UNK]`; do not mistakenly assume the 100-character WordPiece limit bounds the segment or encoded-token scratch.
- Keep normalization operation order and the existing Greek final-sigma discrepancy untouched.

## Required regression coverage

Use the current Python/C++ parity harness and assert exact `input_ids`, `attention_mask`, active IDs, and `basic_tokens` for:

- Empty input; input with no added tokens; a special token at the beginning/end; repeated tokens; adjacent different tokens; and ordinary text before/between/after specials.
- Each configured special literal and mixed punctuation around it; preserve special matching case sensitivity and the longest-same-offset rule even if current configured literals do not overlap.
- Accented and CJK Unicode immediately adjacent to specials on both sides; supplementary-plane Unicode adjacent to specials.
- Malformed UTF-8 before/after a special and embedded NUL in ordinary text, confirming length-based decoding rather than terminator-based decoding.
- Maximum 4,096-byte ASCII, maximum CJK-heavy, all-removed and over-limit 4,097-byte rejection.
- A 4,096-byte single ordinary run that becomes one basic token, to verify the segment copy is gone while expected output/scratch token copies remain.
- Truncation boundaries where the token causing truncation remains in `basic_tokens`; added-token segments at the boundary.
- Workspace output ownership: preserve a complete result, reuse the same unchanged workspace for another input, and verify every field of the earlier result.
- Cold and warm allocation profiles with at least three repetitions, reporting allocation count, gross requested bytes, peak live requested payload, total-live peak, largest request, retained workspace capacity, and per-buffer capacities. Ensure instrumentation does not reset away workspace allocations made before an epoch.

Do not change Python fixtures to accommodate a range implementation. Preserve the current final-sigma assertion separately; it is unrelated to this optimization.

## Recommended implementation sequence

1. Change only internal `InputSegment` storage from owning text to `offset`/`length` plus existing ID/flag. Keep the vector, scan order, matching priority and cursor updates unchanged.
2. Add bounded internal range access and a pointer/length UTF-8 scalar decoder entry point; preserve the existing byte-validation and one-byte invalid-sequence advancement behavior.
3. Make normalization consume the ordinary range directly in both count and emission passes. Do not change cleaning, lowercasing, final-sigma, decomposition, ordering or accent filtering.
4. For special segments, copy the exact matched range directly into output-owned `basic_tokens`; do not store source views beyond the call.
5. Run the complete tokenizer parity and ownership suites before measuring. Then compare cold and warm profiles with the existing workspace accounting and at least three independent repetitions.
6. Inspect whether any 4,097-byte request remains and attribute it with source-path evidence or new temporary callsite instrumentation. Do not infer identity from request size alone.

## Exact files inspected

- `SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp`
- `SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.hpp`
- `SLM/experiments/experiment_3d_6_revision/embedded_core/bert_mini_vocab.inc`
- `SLM/experiments/experiment_3d_6_revision/embedded_core/tests/test_wordpiece_tokenizer_parity.py`
- `SLM/experiments/experiment_3d_6_revision/embedded_core/tests/memory_profile_runner.cpp`
- `SLM/experiments/experiment_3d_6_revision/embedded_core/tests/allocation_tracker.hpp`
- `SLM/experiments/experiment_3d_6_revision/embedded_core/tools/profile_memory.py`
- `SLM/experiments/experiment_3d_6_revision/embedded_core/tokenizer_workspace_implementation_report.md`

No hardware validation was performed.
