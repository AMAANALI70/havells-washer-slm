# Embedded Core Memory Refactor Report

## Baseline (captured before refactoring)

**Host toolchain:** MinGW GCC 6.3.0, `-std=c++11 -O2`; stack frames measured with `-fstack-usage`. These are host compiler figures, not ESP32-S3 measurements.

### Structure sizes

| Structure | Before |
|---|---:|
| `TokenizedInput` | 52 B (vector control objects only; excludes vector allocations) |
| `PreparedInputs` | 68 B (non-owning tensor views) |
| Decoder `Result` | 2,264 B |
| Clause processor `Result` | 5,964 B |
| Resolver `Result` | 37,408 B |
| Resolver `CandidateTrace` | 32,064 B |
| Resolver `TemperatureRecoveryTrace` | 28,420 B |
| Execution gate `Decision` | 108 B (excludes its string/vector allocations) |

The resolver result was the largest per-request value. Its temperature trace contains two 64-entry arrays of `Mention`; `resolve()` also allocated duplicate local mention arrays before copying them into the trace.

### Host stack-frame measurements

| Function | Before |
|---|---:|
| `candidate_resolver::resolve` | 34,160 B |
| `clause_rules::apply` | 3,104 B |
| `execution_safety::evaluate` | 4,624 B |
| `tokenizer::tokenize(text, vocabulary)` | 496 B |
| `output_decoder::decode` | 432 B |
| `model_input::prepare` | 32 B |

The resolver frame exceeds common embedded task-stack budgets by itself. Its return value is also large, and the function had local arrays for program hits, temperature mentions, conjoined spans and distinct values.

### Allocation and persistent-asset measurements

An instrumented, pre-warmed host request (`tokenize → tensor view → clause rules → resolver → gate`) performed **11,754 C++ `operator new` calls** and requested **171,876 gross bytes** during the measured request. The counter intercepts C++ `new`/`new[]`; allocations made directly through C allocation APIs are not included. This is allocation volume, not peak live heap. The warm-up excludes one-time static regex initialization and vocabulary setup.

The generated source assets are 1,833,539 B (`bert_mini_vocab.inc`) and 136,901 B (`unicode_tables.inc`). In the host tokenizer object, `.rdata` is 522,464 B; target linker placement and flash/RAM mapping are not measured here.

### Baseline limitations

- There was no reliable allocation-free or peak-live-heap measurement for all library internals. `std::regex` and `std::string` can allocate during request processing; the instrumented figure covers intercepted C++ allocation calls only.
- The existing tokenizer output owns several vectors and strings, with additional temporary vectors for decoding, normalization, basic tokens, WordPiece pieces and added-token segments.
- The clause processor and resolver use `std::regex`, temporary substrings and dynamic strings. Their behavior is golden-tested, but their allocation and worst-case runtime bounds are not established.
- No ESP-IDF toolchain, ESP32-S3 memory map, task-stack measurement or hardware is available in this audit.

## Before/after comparison

### Final host measurements

**Same host configuration:** MinGW GCC 6.3.0, C++11, `-O2`; structure sizes from a strict (`-Wall -Wextra -Werror -pedantic`) host executable and stack frames from `-fstack-usage`. These values are specific to this host ABI/compiler and do not predict ESP-IDF placement or task stack use.

| Metric | Before | After |
|---|---:|---:|
| Resolver result size | 37,408 B | 3,088 B |
| Resolver workspace size | Not present | 33,096 B |
| Resolver stack frame | 34,160 B | 2,080 B |
| Clause processor stack frame | 3,104 B | 800 B |
| Largest measured processing frame | 34,160 B (`resolve`) | 4,624 B (`execution_safety::evaluate`) |
| Peak live heap during a request | Not measured | Not measured |
| Intercepted C++ `operator new` calls/request | 11,754 | 11,754 |
| Intercepted gross allocated bytes/request | 171,876 B | 171,876 B |
| Vocabulary and Unicode generated assets | 1,970,440 B combined | 1,970,440 B combined |

After-refactor structure sizes: `TokenizedInput` 52 B (vector control objects only), `PreparedInputs` 68 B, decoder result 2,264 B, clause result 5,964 B, clause workspace 2,312 B, resolver result 3,088 B, resolver workspace 33,096 B, candidate trace 28,992 B, and gate decision 108 B (excluding dynamic allocations). The trace is now caller-owned inside the resolver workspace and the resolved prediction pointer aliases the clause result's adjusted predictions. Consequently, the small resolver result does not mean the combined resolver storage fell to 3 KB: the caller must provision and retain the 33 KB resolver workspace for trace validity.

The post-refactor allocation count was measured with the same warmed host harness by stage: tokenizer plus tensor view 52 calls/4,924 B; clause processing 134/17,460 B; resolver 151/32,732 B; execution gate 11,417/116,760 B. Combined figures are unchanged from baseline. The gate and regex/string-heavy stages still allocate heavily. This harness intercepts C++ `new`/`new[]` only; it is gross allocation volume, not peak simultaneously-live memory, and it does not account for direct C allocation APIs, allocator metadata or fragmentation. Therefore the requested peak-heap metric remains **not measured** rather than inferred from gross bytes.

### Refactoring and ownership

- **Resolver:** large mention arrays, hit arrays, spans, unique-program pointers, distinct temperatures and diagnostic trace storage moved into a caller-owned reusable `Workspace`. `Result` points to the workspace trace and clause-adjusted predictions, with documented lifetime boundaries. Capacity reductions are checked and return explicit errors. Diagnostic overflow is reported instead of silently clipped for the guarded diagnostic paths. The sort used for program hits is stable insertion sort.
- **Clause rules:** candidate, prohibition and positive-match arrays moved into a caller-owned reusable workspace. Result is caller-owned/reusable; insufficient capacity and guarded diagnostic overflow return explicit errors. Prefix-window string copying was removed from boundary scans and the stable ordering is retained with insertion sort.
- **Tokenizer, tensor preparation and decoder:** no behavioral rewrite. Tensor preparation remains a non-owning view; tokenizer still uses vectors and strings, so its allocation count and maximum scratch use are not bounded by the new clause/resolver workspaces.
- **Execution gate:** unchanged. It is currently the largest measured processing stack frame after the refactor and dominates intercepted allocations; strings, vectors and regex-based checks remain dynamic.

### Workspace and pipeline lifetime

Allocate workspaces/results in a caller-owned request context with lifetime spanning each stage; do not put the 33 KB resolver workspace or other large result/workspace objects on the default task stack. Keep raw decoder predictions alive through clause processing, keep the clause result alive while resolving (the resolver result aliases its adjusted predictions), and keep the resolver workspace alive while consuming its trace. A workspace can be reused for the next request only after its previous result/trace has been consumed. `PreparedInputs` is a non-owning view into tokenized storage and must not outlive that storage. Current tests verify explicit reduced-capacity errors and repeated clause/resolver workspace reuse without stale trace/result state.

### Verification and remaining bounds

`python -m unittest discover -s .../embedded_core/tests -p 'test_*.py' -v`: **16 tests passed**. This includes tokenizer parity and prepared tensor view contract, 31-head decoder checks, clause-rule trace parity, resolver intermediate parity, execution-gate parity, and the new workspace exhaustion/reuse test. All eight core `.cpp` translation units also compiled individually with C++11, `-O2`, `-Wall -Wextra -Werror -pedantic`. The full suite does not include a separate state-aware transition test file in this directory; no such test was found here, so that requested coverage is **not verified by this run**.

The workspace arrays have fixed compile-time maximum sizes and explicit runtime capacity checks, but this does not make the full pipeline memory-bounded. Input text and diagnostic strings still use `std::string`; tokenization and safety-gate processing use dynamic standard-library containers; clause and resolver matching still depends on `std::regex`, whose heap and worst-case execution bounds are implementation-dependent. Gross `new` count did not improve, and peak live heap was not measured. No ESP-IDF build, target memory map, RTOS stack watermark or physical hardware validation was performed. The core is **not ready to proceed directly to firmware integration**: first bound or characterize tokenizer/gate allocations and regex behavior, measure peak memory with the eventual ESP-IDF toolchain, then validate available task/heap budgets before integration.

## Follow-up: allocation bounds and reusable request storage (2026-11-01)

### Changes in this follow-up

- **Execution gate:** fixed program expressions and five formerly per-call regex expressions (wash, cold/20, hot/60, soak, timed soak) are now cached as function-local statics. This removes 20 regex compilations from each warmed gate call; it does not remove regex matching or prove zero match-time allocation. Three comparisons that constructed temporary `std::string` objects (`is`, `hasUnknown`, and allowed-program checks) now use `strcmp`.
- **Gate workspace:** added caller-owned `execution_safety::Workspace` with reusable trimmed-text storage. Its text capacity is explicit, defaults to 4,096 bytes, can be lowered by the caller, and returns `kInputTooLong` without truncation. Input unresolved constraints are capped at 32 entries and 255 bytes each, with explicit errors. Gate decisions remain default-deny on input errors. The legacy `evaluate(input)` wrapper remains for existing callers; repeated embedded requests should use `evaluate(input, workspace)`.
- **Tokenizer:** introduced a 4,096-byte input limit with a deterministic `kInputTooLong` tokenizer error. This bounds the input-dependent work and result growth; it does not reuse tokenizer scratch buffers or eliminate its internal vector/string allocations.
- **Request storage:** added `RequestContext`, a caller-owned aggregate for current tokenizer result, tensor views, decoder result, clause/resolver workspaces and results, plus gate workspace and decision. `sizeof(RequestContext)` is **46,984 B** with the host ABI, excluding heap owned by its vector/string members. It is one context per concurrent request. There is not yet a tokenizer scratch workspace, and the pipeline is not allocation-free.
- **Tests:** added maximum/over-limit gate and tokenizer inputs, gate capacity checks, context compilation, and an automated state-aware command-core test.

### Allocation measurement status

The previous figures (11,754 calls / 171,876 gross bytes end-to-end; gate 11,417 / 116,760 B) are historical host measurements recorded before this follow-up. The original instrumentation harness was not present in the working tree, so those figures could not be reproduced against the new implementation. A temporary global `operator new/delete` replacement was attempted, but MinGW's runtime/library allocation boundary caused the replacement to receive pointers not allocated through that replacement; its live-byte accounting was invalid and it was discarded. No current allocation counts, gross bytes, peak live bytes, or size distribution are claimed. Direct C allocation APIs, allocator metadata and fragmentation also remain outside any `operator new` counter. Peak live heap is **NOT MEASURED**.

| Metric | Previous report | This follow-up |
|---|---:|---:|
| Total `operator new` calls/request | 11,754 (historical) | NOT MEASURED |
| Gross allocated bytes/request | 171,876 B (historical) | NOT MEASURED |
| Peak live heap | NOT MEASURED | NOT MEASURED |
| Tokenizer calls / gross bytes | 52 / 4,924 B (tokenizer + tensor stage) | NOT MEASURED |
| Clause calls / gross bytes | 134 / 17,460 B | NOT MEASURED |
| Resolver calls / gross bytes | 151 / 32,732 B | NOT MEASURED |
| Gate calls / gross bytes | 11,417 / 116,760 B | NOT MEASURED |
| Resolver stack frame | 2,080 B | 2,080 B (unchanged source) |
| Clause stack frame | 800 B | 800 B (unchanged source) |
| Largest measured frame | 4,624 B | 4,592 B (`execution_safety::evaluate(input, workspace)`) |
| `RequestContext` object size | Not present | 46,984 B |

The comparison therefore does **not** establish a numerical allocation reduction. Static regex caching removes repeated regex construction and a gate workspace reuses the cleaned-input string, but regex match machinery and output strings/vectors remain dynamic. The tokenizer is input-bounded but still allocates temporary vectors/strings. Clause and resolver still use `std::regex` and dynamically constructed temporaries.

### Regex audit and replacement decision

`execution_safety_gate.cpp` uses static regexes for unsupported hardware requests, timers/features, multistep detection, rpm/temperature parsing, grounding, modification/cycle start, negation and corrections; the fixed program vocabulary was previously reconstructed per evaluation and is now cached. Clause and resolver regex inventories are initialized statically but still use `std::regex_iterator`, captures, lookahead and `icase` matching. Clause/resolver patterns encode match ordering, Unicode-adjacent boundaries and capture semantics. Replacing them with bounded byte matchers without a specification-level equivalent and expanded differential corpus could alter rule precedence, negation scope or diagnostics. No replacement was attempted; this remains a blocker for a hard allocation/runtime bound.

### Verification and readiness

- Embedded core Python suite: **19 tests passed** on the final run (tokenizer and tensor contract, decoder, clause rules, resolver, execution gate, workspace boundaries/reuse, and state-aware command core).
- Python/C++ execution-gate parity: all **30** shared cases pass. Studio Vitest execution-gate parity: all **30** shared cases pass. The frozen fixture was not edited.
- The state-aware command-core test compiles and runs **8 assertions**, including start while running rejection, pause from running, and resume from paused.
- All eight core `.cpp` translation units compile with `-std=c++11 -O2 -Wall -Wextra -Werror -pedantic` on MinGW GCC 6.3.0.
- Stack measurements remain host-only; no new tokenizer/resolver/clause stack reductions were made in this follow-up. Persistent vocabulary and Unicode source assets remain 1,833,539 B and 136,901 B.

The full pipeline still does not meet the stated goal of a predictable bounded allocation footprint: the gate has dynamically owned output vectors/strings and implementation-dependent regex match behavior; tokenizer scratch is not caller-reusable; clause/resolver regex matching is not bounded; allocation/peak instrumentation is unavailable. This work should not advance to ESP-IDF or firmware integration until those bounds are implemented or reliably characterized and the allocator harness works on the selected toolchain.

## Follow-up: reliable host allocation instrumentation (2026-11-01)

This section supersedes the prior follow-up's statement that no repeatable allocation or peak-live measurement was available. The older values of 11,754 calls / 171,876 B and 11,417 gate calls / 116,760 B are invalid for comparison: they came from a harness that did not reliably match allocations to the runtime that freed them. They are retained above only as historical text and must not be used as baseline measurements.

### Method and limits

`tools/profile_memory.py --repetitions 3` builds a temporary MinGW executable using GCC 6.3.0 (`mingw32`), C++11, `-O2 -Wall -Wextra -Werror -pedantic`, static libstdc++/libgcc, and GNU ld `--wrap` for scalar/array throwing and nothrow `new`, plus matching sized/unsized/nothrow deletes. The wrappers forward to the real runtime operators and store a private aligned size header. The executable's imports are checked to ensure the C++ runtime DLLs are not involved. An instrumentation self-test covers `std::string`, `std::vector`, `new[]` and their frees; it passed.

The wrapper header is 24 B on this MinGW ABI. Reported allocation/free bytes are requested C++ payload bytes. Header bytes are listed separately; runtime allocator metadata, alignment/rounding beyond the request, fragmentation, direct `malloc`/`calloc`/`realloc`/`free`, C-runtime allocations not routed through wrapped C++ operators, stack, and static storage are not measured. `peak_live_requested_bytes` is the peak sum of payloads allocated during the current epoch; it excludes allocations made in earlier epochs (including pre-existing request-context storage). Therefore these are repeatable host C++-operator measurements, not total process heap or ESP32 memory estimates.

Each process runs three full warm-up requests before stage sampling so static regex initialization, tokenizer tables and reusable workspaces are initialized. The profiled model outputs are synthetic 31-head logits: this measures the C++ post-tokenization pipeline and does not include BERT inference. Three independent process repetitions produced identical allocation counts, requested byte counts, peaks, largest requests and histograms (min=max for every reported metric).

### Warmed stage measurements

Representative short request: “Start the cotton cycle at 40 C and add an extra rinse.” `peak` is peak live requested payload during that stage epoch; `live` is payload still live at the snapshot. Histogram columns count intercepted allocations by requested payload size: `≤16`, `17–32`, `33–64`, `65–128`, `129–256`, `257–512`, `513–1,024`, `1,025–4,096`, `>4,096` B.

| Stage | Alloc/free calls | Gross allocated/freed (B) | Peak/live at snapshot (B) | Largest (B) |
|---|---:|---:|---:|---:|
| Tokenizer | 54 / 50 | 5,034 / 2,986 | 2,135 / 2,048 | 768 |
| Tensor preparation | 0 / 0 | 0 / 0 | 0 / 0 | 0 |
| Decoder | 0 / 0 | 0 / 0 | 0 / 0 | 0 |
| Clause processor | 136 / 136 | 17,557 / 17,557 | 2,591 / 0 | 1,216 |
| Candidate resolver | 179 / 179 | 36,446 / 36,446 | 2,558 / 0 | 2,200 |
| Execution gate | 94 / 91 | 19,664 / 19,540 | 1,904 / 124 | 1,784 |
| Complete warmed pipeline | 463 / 456 | 78,701 / 76,529 | 4,639 / 2,172 | 2,200 |

The corresponding stage histograms were:

| Stage | `≤16` | `17–32` | `33–64` | `65–128` | `129–256` | `257–512` | `513–1,024` | `1,025–4,096` | `>4,096` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tokenizer | 26 | 7 | 6 | 4 | 7 | 2 | 2 | 0 | 0 |
| Clause processor | 0 | 0 | 91 | 4 | 32 | 1 | 5 | 3 | 0 |
| Candidate resolver | 1 | 8 | 106 | 18 | 14 | 9 | 12 | 11 | 0 |
| Execution gate | 0 | 4 | 56 | 5 | 3 | 16 | 7 | 3 | 0 |
| Complete warmed pipeline | 27 | 19 | 259 | 31 | 56 | 28 | 26 | 17 | 0 |

The tokenizer's residual 2,048 B at the stage boundary and the gate's residual 124 B are still live intercepted allocations; they are not silently counted as freed. Tensor preparation and the decoder made no intercepted C++ allocations in this tested path. This does not imply that their transitive dependencies or a future inference runtime are allocation-free.

### Stress, reuse, contexts and object sizes

The maximum accepted tokenizer input is 4,096 bytes (`"a "` repeated 2,048 times), which stresses 2,048 ordinary tokens. Its complete synthetic pipeline made 463 allocations / 457 frees, requested 271,298 gross bytes / freed 265,539 B, reached 94,253 B peak live payload, retained 5,759 B at the snapshot, and made a largest single request of 49,152 B. The `>4,096 B` histogram bin had 12 allocations; these large requests are chiefly input-dependent tokenizer storage. This indicates that the input cap bounds length but does not bound the pipeline to small scratch buffers.

Across 100 mixed short, medium, 1,000-character and maximum-size requests using one reused `RequestContext`, the harness recorded 46,275 allocations / 46,269 frees, 13,782,075 B gross requested / 13,776,316 B freed, 96,973 B peak live payload, and 5,759 B live at snapshot. The peak is the maximum within the epoch, not cumulative allocation volume. Two sequentially created heap-owned contexts (short request then maximum request) reached 198,587 B peak live payload and 110,093 B live while both contexts were retained. After both contexts were destroyed, the intercepted allocation count equaled the free count (930 each), gross requested equaled gross freed (452,161 B), and live payload returned to zero. This demonstrates correct lifecycle accounting for intercepted C++ allocations under this harness; it does not bound other heap paths.

Request-context construction alone requested 51,081 B in two allocations (largest 46,984 B, the context object itself, plus a small runtime allocation); the 24 B headers added 48 B separately. Destroying it returned tracked live payload to zero. Host `sizeof` values: `RequestContext` 46,984 B, `TokenizedInput` 52 B (container control objects, excluding owned buffers), `PreparedInputs` 68 B, decoder result 2,264 B, clause workspace/result 2,312/5,964 B, resolver workspace/result 33,096/3,088 B, gate workspace/decision 28/112 B, wrapper header 24 B. One context is required per concurrent request, and its dynamic members add storage beyond `sizeof`.

GCC `.su` stack reports on the same host build: tokenizer with explicit vocabulary 496 B, built-in vocabulary overload 32 B, tensor preparation 32 B, decoder 432 B, clause processor 800 B, candidate resolver 2,080 B, execution gate 4,592 B. These are individual host compiler frames and are not a combined call-chain measurement or ESP-IDF task-stack sizing. The persistent generated source assets remain 1,833,539 B for `bert_mini_vocab.inc` and 136,901 B for `unicode_tables.inc`; source-file sizes are not target flash/RAM placement data.

### Allocation sources and residual risks

Source scanning found no explicit direct C allocation calls (`malloc`, `calloc`, `realloc`, `free`) in the embedded-core C++ files, but runtime/library internals and linked dependencies can still use allocation paths outside these wrappers. Dynamic allocations observed in the tokenizer are associated with UTF-8/normalization codepoint vectors, basic-token and WordPiece vectors/strings, and the output vectors. Clause, resolver and gate stages use C++ regex/string/container operations; the counters show repeated matching/diagnostic work continues to allocate after warm-up. The resolver has the largest short-request gross allocation volume (36,446 B); the gate retains a small amount of dynamic output at its epoch boundary. No source claim of bounded allocator behavior follows from the maximum-input cap.

The 100-request and two-context tests provide reuse/lifecycle observations, not a target memory budget. The instrumentation perturbs each intercepted allocation by its 24 B header, and static initialization is intentionally outside the measured request epochs. The MinGW host numbers, stack reports and asset sizes must not be represented as ESP32-S3 heap, PSRAM, flash placement, latency or stack evidence. A target build and ESP-IDF heap/stack instrumentation remain required before setting a deployment budget.

### Verification for this follow-up

- `python .../tools/profile_memory.py --repetitions 3`: passed; all three processes passed the wrapper self-test and reported identical measurements (all observed ranges had `min == max`). Build used strict C++11 warnings-as-errors flags and verified static C++ runtime linkage.
- Embedded-core Python suite: **20 tests passed**. This includes the automated instrumentation consistency/lifecycle test, tokenizer capacity/parity, tensor views, decoder, clause rules, candidate resolver, gate parity/workspace reuse and state-aware command-core tests.
- Studio execution-gate parity regression: **30 shared cases passed** in Vitest.
- The harness itself strictly compiles the instrumented seven-source pipeline. The separate eight-translation-unit strict compile was performed in the preceding follow-up and is not claimed as newly rerun here.

The instrumentation is now repeatable and useful for finding host C++ allocation hot spots. The pipeline still is not allocation-free or demonstrated to have a bounded total heap footprint, and none of these results establish ESP32-S3 readiness.
