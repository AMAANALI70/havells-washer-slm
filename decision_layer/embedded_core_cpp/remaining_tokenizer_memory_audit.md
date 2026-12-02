# Remaining embedded tokenizer memory audit

**Date:** 2026-11-11  
**Scope:** Read-only review of dynamic allocations and their lifetimes in `wordpiece_tokenizer.cpp`, using the current tokenizer implementation and MinGW allocation profiler. No source or test files were changed. The only file created for this task is this report.

## Summary

The measured 16,416-byte request has a direct code-level match in `normalize()`: `nfd.reserve(lowered.size() + 8)` requests 4,104 `uint32_t` slots for the 4,096-codepoint ASCII and CJK-heavy stress inputs. With `sizeof(uint32_t) == 4`, that request is 16,416 bytes. This is strong source-based attribution, but the existing profiler records allocation size and epoch only; it does not attach a C++ callsite to the request. Therefore the exact allocation's callsite is **not independently instrumented**.

The three large normalization vectors (`cleaned`, `lowered`, `nfd`) overlap. For either stress input, code-derived requested element storage is 16,384 + 16,384 + 16,416 = **49,184 bytes** at the normalization peak, assuming the current MinGW `std::vector::reserve` capacity equals the requested element count. This is an estimate from code and platform behavior, not an independently sampled capacity trace. A copied 4,096-byte ordinary segment held in `splitAddedTokens()` overlaps this phase and requests 4,097 bytes including the string terminator in the profiled allocator, explaining most of the gap to the measured 53,321-byte peak. The profiler does not identify that peak composition either.

Highest-value next steps are: (1) add caller-owned reusable tokenizer scratch storage to avoid repeated vector allocation/growth; (2) remove or avoid copying ordinary input segments; and (3) separately investigate normalization buffer reuse only with proof that final-sigma context, Unicode expansion and decomposition behavior remain exact. Do not collapse the normalization vectors in place based on the current audit alone.

## Measured facts

The current baseline values supplied for this audit are consistent with the profiler configuration and its 4,096-byte stress inputs:

| Case | Peak live intercepted payload | Largest request |
|---|---:|---:|
| Short | 2,135 B | 768 B |
| Maximum ASCII (`"a "` × 2,048) | 53,321 B | 16,416 B |
| CJK-heavy (1,365 × `洗` + `a`) | 53,321 B | 16,416 B |
| All removed (4,096 NUL bytes) | 8,234 B | 4,097 B |

The profiler wraps selected scalar/array C++ `operator new` and delete forms, reports requested payload bytes, and self-checks known `string`, `vector`, and array allocations. Its own documentation says it does not count direct `malloc`/`calloc`/`realloc`/`free`, allocator metadata, fragmentation, stack use, or static storage. It does not record call stacks, allocation type, or vector capacity. The values above are not total process heap or ESP-IDF heap measurements.

## Allocation and lifetime map

Line references below refer to `wordpiece_tokenizer.cpp` in this workspace.

| Allocation or buffer | Creation / growth | Lifetime and overlap | Role / notes |
|---|---|---|---|
| `TokenizedInput result` vectors | `active_token_ids` grows from pushes/inserts; `basic_tokens` grows per emitted token; `input_ids` and `attention_mask` assign 96 values | Owned by returned `TokenizedInput`; persists after tokenization | Returned outputs. The 96-element `int64_t` vectors request 768 bytes each on this 32-bit host (`96 × 8`); the observed short-case 768-byte largest request is consistent with one such vector, but the profiler does not prove which one. `active_token_ids` is bounded by sequence handling; diagnostics keep `basic_tokens` through return. |
| `segments` vector and ordinary segment strings | `splitAddedTokens()` [336–367]; each ordinary span uses `text.substr()` [355] and is stored in `InputSegment` | Entire `tokenize()` loop; overlaps normalization and tokenization | The no-added-token stress text becomes one copied ordinary segment. Its string allocation is 4,097 bytes for 4,096 bytes plus terminator under the host string implementation, matching the all-removed largest request. In ordinary text with added tokens, each segment is separately copied. |
| `cleaned` vector | Exact count + `reserve(cleanedSize)` [222–236] | Lives until `normalize()` returns; overlaps `lowered` and `nfd` | Holds decoded, filtered/expanded scalars. Maximum ASCII produces 4,096 values; the CJK input produces 4,096 due to three-codepoint spacing expansion. Code-derived request: 16,384 bytes. |
| `lowered` vector | `reserve(cleaned.size())` [238–249] | Lives through the rest of `normalize()`; overlaps `cleaned` and `nfd` | Full-context lowercase output; final sigma scans `cleaned` on both sides, so lowercasing cannot simply stream while reading and overwriting the same sequence without a separately justified algorithm. Code-derived request for the two stress cases: 16,384 bytes. |
| `nfd` vector | `reserve(lowered.size() + 8)` [251–273]; recursive decomposition pushes into it | Lives through `normalize()` and is returned as normalized codepoints; `cleaned` and `lowered` are destroyed as the function exits | Explicitly requests 16,416 bytes for either maximum case. Includes canonical decomposition and ordering; accent marks are compacted in place before return. This is the code-level source corresponding exactly to the measured largest request. |
| UTF-8 `decodeUtf8()` vector `out` | `push_back()` without reserve [103–110] | During WordPiece on a non-direct-hit basic token | Growth-policy allocations; maximum per-word size is limited by the 100-character rule [311–312]. It does not decode the whole 4,096-byte input in one call for the stress cases. |
| WordPiece `ids` vector | `push_back()` [313–326] | During one word's processing; copied/moved into the caller's `pieces` temporary, then inserted into result IDs | Small in normal cases; bounded by word/sequence limits. `pieces` is destroyed after each basic token callback. |
| Encoded token and WordPiece strings | `encode()` grows `result` by `push_back()` [275–279]; WordPiece assembles `piece` from a prefix and encoded substring [319] | `basicTokenize()` creates one string for the callback [289–305]; during greedy WordPiece, repeated `piece` strings are created as candidate spans shrink | String SSO may avoid heap allocation for short tokens. Longer tokens can allocate repeatedly while trying subpieces. These are potential churn in pathological long words, not evidence for the 16,416-byte request. |
| Added-token segment strings | `InputSegment` stores `added->content` as an owning `std::string` [360] | Until all segments are processed | Small literals may use SSO; no allocation count is attributable from current profiler data. |
| Decoder scalar and loop variables | Stack values [75–100] | Per UTF-8 scalar | No dynamic allocation. |

Persistent compile-time arrays (`unicode_tables.inc`, `bert_mini_vocab.inc`) are static read-only data, not per-request dynamic allocations. The original input string is owned by the caller and was constructed before the tokenizer-only profiling epoch in the harness.

## Normalization peak overlap

For maximum ASCII, UTF-8 cleaning emits one codepoint per input byte, so the exact cleaned size is 4,096. For the CJK-heavy case, each `洗` becomes space + CJK scalar + space, and the trailing ASCII `a` contributes one; 1,365 × 3 + 1 = 4,096. With 4-byte `uint32_t` elements:

- `cleaned.reserve(4096)`: 16,384-byte request.
- `lowered.reserve(4096)`: 16,384-byte request.
- `nfd.reserve(4104)`: 16,416-byte request.
- Sum of these simultaneous payload requests: 49,184 bytes.
- Ordinary `text.substr()` for the full segment: 4,097-byte request on the host string implementation, retained while normalization runs.
- Combined code-derived subtotal: 53,281 bytes, before vector/string object storage and any other temporary allocation.
- Observed whole-tokenizer epoch peak: 53,321 bytes.

The 40-byte difference is not attributed by the profiler and must not be assigned to a specific object without a callsite/capacity trace. Also, the `reserve()` values are requested capacities; the measured profiler sees requested byte sizes, not vector `capacity()` values. The match to a 16,416-byte request is exact for the explicit `nfd` reserve, while its callsite attribution remains technically unproven.

After `normalize()` returns, `cleaned` and `lowered` are destroyed, while the returned `nfd` vector is consumed by `basicTokenize()`. WordPiece scratch therefore overlaps the returned normalized vector and the copied `segments` vector/string, but not the three normalization buffers together. `TokenizedInput` output buffers are constructed/filled at the end and persist to the return; transient normalization storage has then been released.

## Capacity growth vs explicit reserves

**Explicit reserve sites:**

- `cleaned.reserve(cleanedSize)` [231], exact cleaned output count.
- `lowered.reserve(cleaned.size())` [239].
- `nfd.reserve(lowered.size() + 8)` [252]; this intentionally adds eight `uint32_t` slots and is the largest explicit request for both maximum stress cases.

**Potential growth-policy allocations:**

- `decodeUtf8::out`, `wordpiece::ids`, `TokenizedInput::active_token_ids`, `basic_tokens`, and `segments` grow via `push_back`/`insert` without explicit reserve.
- `decomposeCanonical` appends into `nfd`, but the +8 reserve is not a proven upper bound on decomposition expansion for arbitrary input. If expansion exceeds it, `nfd` may grow and transiently overlap its old and new storage during reallocation.
- `encode()` and WordPiece candidate strings grow without reserve. The concatenation at [319] may create intermediate strings depending on C++ library optimization and SSO.
- `segments` growth can reallocate `InputSegment` objects. Segment text storage has separate allocations for long ordinary spans.

The profiler's allocation count and size histogram expose aggregate growth traffic, not which of these paths triggered each allocation. It is therefore not possible to assign every measured allocation to a container from current tooling.

## Diagnostic and output memory

`basic_tokens` contains one string per emitted basic token, including the token that triggers truncation. For max sequence inputs, tokenizer logic stops emitting more basic tokens after token capacity is exhausted; the diagnostic vector is consequently bounded in these cases, rather than storing every lexical token in the 4,096-byte input. Short words generally fit the host `std::string` small-string buffer, so their characters may not have separate heap allocations, but the vector's backing array still allocates. The actual host SSO threshold is library-specific and was not separately measured.

`active_token_ids`, `input_ids`, and `attention_mask` are output storage. The latter two are fixed at 96 × `int64_t` each. They are persistent in the returned object, not scratch. Reusing normalization buffers does not remove these required outputs. The short-input largest request of 768 bytes is consistent with one 96-element output vector, but exact identity is unverified absent callsite tracing.

## Optimization candidates

| Rank | Candidate | Expected benefit | Risk / constraints |
|---|---|---|---|
| 1 | Add a caller-owned reusable tokenizer workspace retaining capacity for `cleaned`, `lowered`, `nfd`, UTF-8 decode scratch, and WordPiece ids/string scratch. Keep output vectors owned by `TokenizedInput`. | Reduces repeated request allocations and gross bytes after warm-up; may avoid reallocation overlap when retained capacities cover workload. It does not automatically reduce the first-call peak or the required 49,184-byte simultaneous normalization payload. | Medium API/integration risk: workspace lifetime, concurrency, reset discipline, maximum retained capacity and caller ownership must be explicit. Reusing backing storage must not alias returned outputs. Preserve current overloads or provide a safe compatibility path. Measure cold and warmed behavior separately. |
| 2 | Process ordinary spans by byte range/reference rather than copying them into owning `InputSegment::text`; retain added-token literals by ID/reference. | Removes the 4,097-byte whole-segment copy in max ASCII/CJK and all-removed cases; expected measured peak reduction is approximately that request plus small segment-container overhead if no other behavior changes. | Medium correctness risk: added-token matching and segment boundaries must exactly preserve current handling; lifetimes must remain tied to original input. Do not normalize across added-token boundaries. |
| 3 | Reassess `nfd.reserve(lowered.size() + 8)` and decomposition expansion bounds; consider exact decomposition count before filling or a proven tighter capacity strategy. | Could reduce the explicit maximum request by 32 bytes if the +8 allowance is unnecessary for tested ordinary inputs; a count pass might avoid growth for arbitrary decomposition. This alone is small compared with the full normalization overlap. | High behavior/performance risk: recursive canonical mappings and Hangul expand; under-reservation creates reallocation and may increase peak. Requires a rigorous bound/count and Unicode regression corpus. |
| 4 | Reuse/compact normalization buffers to avoid `cleaned` + `lowered` + `nfd` overlap. | Potentially largest peak reduction, up to one or more 16 KiB buffers in the current stress cases. | High risk. Final sigma depends on original full-sequence context; case mappings can expand; canonical decomposition can expand and ordering swaps elements. No in-place transformation is recommended without a separate proof over all configured Unicode tables and exact parity tests. |
| 5 | Reduce or make `basic_tokens` diagnostics optional/caller-provided. | May reduce persistent output allocation and string/vector churn when callers do not need diagnostics. | Observable API/diagnostic behavior changes; not recommended before confirming all consumers and preserving the current default behavior. |

## Recommended next implementation

Start with a caller-owned reusable scratch workspace while preserving the existing result ownership and behavior. Reuse only internal scratch buffers; never return a view into workspace memory as `TokenizedInput` output. Keep the current final-sigma and normalization stages semantically separate. In a separate, narrowly scoped follow-up, replace owning ordinary `InputSegment` strings with source byte ranges while preserving added-token splits.

Validate with exact Python/C++ token IDs, attention masks, active IDs, and `basic_tokens` for the existing corpus plus 4,096-byte ASCII, CJK-heavy, all-removed, malformed UTF-8, added-token boundaries, long-word/100-character boundaries, and 4,097-byte rejection. Profile cold and warmed repeated calls, recording allocation counts, gross bytes, peak live bytes, and largest request for each case. Check that workspace reuse does not alter output ownership, retain unbounded input-derived capacity, or break concurrent callers. Compile under C++11 with `-Wall -Wextra -Werror -pedantic`.

## Known tokenizer discrepancy

The existing Greek final-sigma Python/C++ discrepancy remains documented and untouched. C++ applies contextual final-sigma mapping and may emit U+03C2 where the pinned Python tokenizer emits U+03C3. Do not use changed expected fixtures to conceal it; any later refactor must preserve current C++ behavior unless separately authorized to resolve the parity issue.

## Exact files inspected

- `SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp`
- `SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.hpp`
- `SLM/experiments/experiment_3d_6_revision/embedded_core/tests/memory_profile_runner.cpp`
- `SLM/experiments/experiment_3d_6_revision/embedded_core/tests/allocation_tracker.hpp`
- `SLM/experiments/experiment_3d_6_revision/embedded_core/tools/profile_memory.py`
- `SLM/experiments/experiment_3d_6_revision/embedded_core/request_context.hpp`
- `SLM/experiments/experiment_3d_6_revision/embedded_core/utf8_cleaning_memory_implementation_report.md`

No hardware/ESP-IDF memory measurements were available or attempted.
