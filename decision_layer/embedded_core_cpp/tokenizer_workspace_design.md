# Tokenizer workspace design

**Date:** 2026-11-11  
**Status:** Read-only design; no source or test files modified.  
**Scope:** Reusable caller-owned scratch for the embedded tokenizer. Normalization behavior, Python fixtures, output ownership, and ordinary-segment ownership remain unchanged.

## Recommendation

Add an explicit `TokenizerWorkspace` overload and keep one workspace in each long-lived `RequestContext`. The workspace owns only tokenizer scratch storage and has no global mutable state. Preserve each normalization stage as a separate buffer (`cleaned`, `lowered`, `nfd`) so final-sigma context, case expansion, canonical decomposition, and ordering retain their current semantics.

The normalized `nfd` buffer can be consumed by `basicTokenize()` by const reference while it remains in the workspace. `basicTokenize()` and its WordPiece callbacks must finish before the next normalization reuses that buffer. No output in `TokenizedInput` may refer to workspace storage.

## Proposed structure and ownership

Proposed C++11 shape (illustrative; no implementation was made):

```cpp
struct TokenizerWorkspace {
  // Normalization scratch. Keep these stages separate.
  std::vector<uint32_t> cleaned;
  std::vector<uint32_t> lowered;
  std::vector<uint32_t> normalized;  // current local `nfd`

  // Per-word WordPiece scratch.
  std::vector<uint32_t> decoded_chars;
  std::vector<int32_t> wordpiece_ids;
  std::string encoded_token;
  std::string candidate_piece;

  void reset();                 // clear lengths, retain capacities
  void trimTo(std::size_t byte_budget);  // release excess capacities
  std::size_t retainedBytes() const;
};
```

Fields may instead be private with implementation accessors. If public fields are chosen, document them as implementation scratch and prohibit callers from storing output views into them. Include `std::size_t` capacity accounting and guard its sum against overflow.

| Storage | Reusable? | Why / lifetime rule |
|---|---|---|
| `cleaned` | Yes | Refilled for each ordinary text segment. Must remain intact until lowercasing, including contextual final-sigma checks, has completed. |
| `lowered` | Yes | Refilled from `cleaned`; retained separately because canonical decomposition consumes the full lowercase sequence. |
| `normalized` (`nfd`) | Yes | Receives decomposition, ordering, and in-place accent compaction. Read by `basicTokenize()` until the segment's callback loop ends; only then may the next segment clear/reuse it. |
| UTF-8 decoded codepoints for one WordPiece | Yes | At most one word's scratch; clear and refill for each non-direct-hit word. |
| WordPiece ID scratch | Yes | Refilled per word, consumed immediately to append values into output-owned `active_token_ids`. |
| Encoded token / candidate piece strings | Yes | Scratch only. Clear before each use and append into reusable capacity; never move these buffers into output. |
| `InputSegment` vector and owned segment strings | No, in this change | Ordinary segment ownership is explicitly out of scope. Continue using the current local vector and `substr()` copies; address separately. |
| `TokenizedInput` output vectors and `basic_tokens` strings | No | Must remain independently owned after return and after later workspace reuse. |
| Input text and vocabulary | No | Borrowed input for the duration of the call; immutable vocabulary remains caller/global read-only data. |

## API and backward compatibility

Keep existing entry points:

```cpp
TokenizedInput tokenize(const std::string& text, const Vocabulary& vocabulary);
TokenizedInput tokenize(const std::string& text);
```

Add explicit reusable-workspace overloads:

```cpp
TokenizedInput tokenize(const std::string& text,
                        const Vocabulary& vocabulary,
                        TokenizerWorkspace& workspace);
TokenizedInput tokenize(const std::string& text,
                        TokenizerWorkspace& workspace);
```

The no-workspace overloads should construct a local workspace and delegate. That preserves source compatibility and behavior for existing callers, while only callers that pass a retained workspace receive warm-call reuse. The built-in-vocabulary overload should continue using the immutable `BertMiniVocabulary`; do not add a static mutable workspace.

On entry, clear logical sizes in reusable scratch but keep capacities. On all normal/error returns, scratch contents are unspecified and may be cleared, while retained capacity follows policy. `TokenizedInput` is constructed and populated in its own vectors/strings. Reusing or trimming the workspace later must not change a previously returned result.

`RequestContext` currently owns `TokenizedInput tokenized` and is documented as one in-flight request context. Add one `tokenizer::TokenizerWorkspace` member alongside it, and have the pipeline call the explicit workspace overload. Keep one `RequestContext` per concurrent request, as the existing context contract already requires. Do not place this enlarged context on a small task stack without measuring it in the target build.

## Normalization storage reuse and `nfd` consumption

The current normalization algorithm has three logically distinct full-sequence buffers:

1. Decode and clean into `cleaned`.
2. Lowercase into `lowered`, reading contextual information from the complete `cleaned` vector.
3. Canonically decompose, reorder, and compact marks into `nfd`.

The workspace should retain and clear each vector between calls, but not merge their contents in place. The current Greek final-sigma behavior reads preceding and following codepoints; case mappings may expand; decomposition may expand; and canonical ordering mutates the decomposed sequence. Reusing the same allocation for separate stages would require an algorithmic proof and risks changing behavior. Keeping the three buffers separate eliminates repeated allocation after warm-up without changing the transformations.

Avoid returning `nfd` by value from the internal normalizer. Use an internal fill operation such as `normalizeInto(text, workspace)` and pass `workspace.normalized` by `const std::vector<uint32_t>&` to `basicTokenize()`. This is safe because the callback and all WordPiece work for that segment complete synchronously before the segment loop advances. The workspace vector is not modified while read. This avoids an unnecessary vector copy; current C++11 return-value optimization/move may already avoid a deep copy, so the benefit is principally explicit lifetime and reuse, not a claim that a copy is currently measured.

WordPiece should similarly operate on reusable scratch: decode into `decoded_chars`, build IDs in `wordpiece_ids`, use the encoded/candidate strings as temporary buffers, then copy only ID values and the basic-token diagnostic string into `TokenizedInput`. Do not move `wordpiece_ids` or any string scratch into the result.

## Buffer lifetime diagram

```text
tokenize(text, vocabulary, workspace)
│
├─ TokenizedInput result (output-owned; survives return)
├─ splitAddedTokens(text) local segments and ordinary text copies [unchanged]
│
└─ for each ordinary segment, synchronously:
   ├─ clear workspace.cleaned / lowered / normalized; retain capacity
   ├─ fill cleaned ──> fill lowered ──> fill normalized (nfd)
   │      all three buffers overlap during normalization
   ├─ basicTokenize(workspace.normalized by const reference)
   │   └─ callback:
   │      ├─ copy basic token into result.basic_tokens
   │      └─ WordPiece scratch: decoded_chars, wordpiece_ids,
   │         encoded_token, candidate_piece
   │         └─ append ID values to result.active_token_ids
   └─ callback finishes; normalized may now be cleared for next segment
│
└─ pad result-owned input_ids and attention_mask; return result

workspace scratch capacities remain owned by the caller after return
```

The existing ordinary-segment copies remain alive through the whole tokenize call and may overlap the normalization scratch. This design does not address them.

## Reset, reuse, and retention policy

- `reset()` should call `clear()` on every scratch vector/string, preserving capacity. It should not touch any completed `TokenizedInput`.
- Start every public workspace overload from a clean logical state, including early errors such as oversized input or vocabulary special-token mismatch. Alternatively use a scope guard to clear sizes on every exit; do not leave stale data as a hidden input to the next call.
- `retainedBytes()` should report capacity payload, not `size()`: sum `capacity() * sizeof(value_type)` for vectors and the implementation's documented string capacity measure. Report `sizeof(TokenizerWorkspace)` separately because the object includes container headers.
- Define a fixed caller-selected retention budget. After a call or at an explicit maintenance point, if retained scratch exceeds that budget, release selected largest buffers using swap-with-empty; `shrink_to_fit()` is non-binding in C++11. Choose trim order by largest capacity first and continue until within budget. Keep the budget and per-buffer maximums configurable for target integration.
- The budget must be selected from a target RAM allocation plan, not host results. The accepted input limit bounds raw input at 4,096 bytes, but Unicode CJK expansion and configured lowercase/decomposition mappings expand codepoint counts. Before setting per-vector hard caps, compute verified upper bounds from the actual normalization tables and test them; otherwise use the aggregate trim budget and allow normal vector growth.
- A practical default policy is retain capacities for ordinary/medium requests and trim only buffers above a documented large-request threshold at call end. Do not silently retain arbitrarily large caller-supplied values if future limits change. Current 4,096-byte cap makes growth finite for current code/configuration, but a byte budget is still useful because multiple workspaces multiply retention.

## Concurrency and `RequestContext`

`TokenizerWorkspace` has mutable vectors and strings and is not thread-safe for concurrent use. One workspace is required per simultaneous tokenizer call. Separate callers with separate workspaces are independent; there must be no static scratch or singleton workspace. Sharing a workspace requires external serialization.

Adding it to `RequestContext` increases the context's fixed `sizeof` by container/string headers; heap backing capacities are allocated on first use and remain until trim or destruction. If a context pool supports multiple concurrent requests, its retained scratch multiplies by pool size. Ensure the owning context is allocated in suitable memory and not on a constrained task stack. The old convenience API remains usable but does not amortize capacity across calls because its local workspace is destroyed after each invocation.

## Cold and warm measurements

The current profiler resets epoch counters in `allocation_tracker::begin()`. It counts allocations made during the epoch, but **does not count pre-existing workspace allocations as live bytes**. A warm profile that begins after workspace preparation would therefore understate total live payload if it reports only `peak_live_requested_bytes`.

Report these measures separately for each input case (short, maximum ASCII, CJK-heavy, all removed, and a mixed sequence):

1. **Cold first call:** Create an empty workspace and result before beginning the epoch; start the epoch immediately before `tokenize(text, workspace)`. Keep the returned result alive through the snapshot. Report allocation count, gross requested bytes, peak live requested bytes, and largest request. Record workspace retained capacity immediately after the call and report it separately.
2. **Warm repeated call:** Prime workspace on the same case, destroy the prior result outside the measurement epoch, then begin a new epoch and call tokenize again. Keep the new result alive through snapshot. Report per-call allocations/gross/peak/largest; separately record retained workspace capacity at epoch start and end.
3. **Total-live view:** Include pre-epoch workspace backing capacity in a distinct baseline field. Report an estimated combined bound as `workspace retained capacity at epoch start + epoch peak live requested payload`, with a note that growth/reallocation may make this conservative because the old workspace block is already part of the baseline while the new block is counted in the epoch. For exact whole-process live payload, extend instrumentation to track allocation ownership and live allocations across epochs rather than resetting all live accounting at `begin()`.
4. **Capacity report:** Snapshot each vector/string `capacity()` and convert to payload bytes before and after each call. Include `sizeof(TokenizerWorkspace)` and `sizeof(TokenizedInput)` separately. Do not infer retained capacity from gross allocation totals.
5. **Repeated sequence:** Measure repeated same-size calls and alternating short/max/CJK/all-removed calls. This reveals whether one large request keeps all buffers at their high-water capacity and whether trim policy releases them. Keep returned outputs alive during at least one reuse test to prove independent ownership.

Use at least three independent process repetitions, keep the existing allocation instrumentation self-test, and compile with C++11 `-Wall -Wextra -Werror -pedantic`. Host profiles describe host `operator new` payload only; they do not establish ESP-IDF heap capability, PSRAM placement, internal-RAM availability, fragmentation, or ESP-DL coexistence.

## Expected effects, risks, and limits

**Expected:** Cold first-call peak should be broadly similar to the current tokenizer peak because all three normalization stages are still required concurrently and ordinary segment ownership is unchanged. Cold gross may differ slightly due to scratch initialization choices. Warm calls should remove repeated allocations for scratch buffers once capacities are sufficient; output vectors/strings and ordinary segment copies will still allocate as needed. Retained memory increases: the current maximum ASCII/CJK case has code-derived normalization payload requests of 49,184 bytes (16,384 + 16,384 + 16,416) that would remain resident after a workspace-backed call, plus other scratch capacities. Exact retained capacity is library-specific and must be measured. A warm profile can show near-zero scratch allocation while still holding this memory.

Risks include stale sizes across errors, accidental output aliasing, reusing `normalized` before callbacks finish, capacity retention across a context pool, false memory savings from an epoch-only profiler, and larger context objects. Keep the Greek final-sigma discrepancy unchanged. No ESP32-S3 memory saving is claimed based on host profiling.

## Implementation sequence and acceptance checks

1. Add the workspace type and workspace-taking overloads; preserve both legacy overloads.
2. Move only scratch vectors/strings into workspace and make reset/trim accounting explicit. Keep segment ownership local and unchanged.
3. Fill normalization workspace stages in the existing order and consume normalized storage by synchronous const reference without copying.
4. Reuse WordPiece scratch and copy outputs into independently owned result containers.
5. Add ownership tests: retain result A, tokenize request B with the same workspace, then verify every field of A is unchanged; verify separate workspaces do not affect each other; exercise early error/reset paths.
6. Run full Python/C++ tokenizer parity, including malformed UTF-8, combining reorder, Hangul, CJK, added-token boundaries, sigma, 4,096-byte stress inputs and 4,097-byte rejection. Do not change Python fixtures.
7. Run cold, warmed, capacity-retained, mixed-size and live-baseline profiling as specified above. Report allocations, gross bytes, peak payload, largest request, and retained capacity separately.

## Exact files inspected

- `SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.hpp`
- `SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp`
- `SLM/experiments/experiment_3d_6_revision/embedded_core/request_context.hpp`
- `SLM/experiments/experiment_3d_6_revision/embedded_core/tests/memory_profile_runner.cpp`
- `SLM/experiments/experiment_3d_6_revision/embedded_core/tests/allocation_tracker.hpp`
- `SLM/experiments/experiment_3d_6_revision/embedded_core/tools/profile_memory.py`
- `SLM/experiments/experiment_3d_6_revision/embedded_core/remaining_tokenizer_memory_audit.md`

No hardware/ESP-IDF validation was performed.
