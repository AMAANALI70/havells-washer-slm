# ESP32-S3 tokenizer and RequestContext integration readiness

**Audit date:** 2026-11-11  
**Scope:** Read-only review of `embedded_core/` for eventual ESP-IDF integration. No code, firmware, build configuration, or test fixture was changed. No ESP32-S3 hardware or ESP-IDF build was available in this audit.

## Verdict

**Not ready for direct ESP-IDF integration or a target memory budget.** The tokenizer is C++11-compatible on its tested MinGW toolchain and has strong host parity/profiling evidence. The repository does not contain an ESP-IDF component/build manifest, pinned IDF/toolchain version, memory capability configuration, target linker map, or target profiling results. `RequestContext` is a large aggregate, persistent scratch and result allocations remain dynamic, the regex-dependent rules/resolver/gate have implementation-dependent allocations, and the full call-chain stack has not been measured on ESP-IDF.

This is a readiness assessment, not a finding that the design cannot run on the ESP32-S3. PSRAM may provide suitable storage for much of the CPU-only tokenizer working set if the exact board and IDF configuration support it, but current default `std::vector`/`std::string` allocations have no explicit memory-region contract.

## Dependency and build audit

The core uses C++11 language and standard-library features: fixed-width integer types, `std::string`, `std::vector`, algorithms, `<regex>`, `<cmath>`, `<cstring>`, `<cstdlib>`, `<cstdio>`, and `<limits>`. No third-party C++ library is directly included in the core. `bert_mini_vocab.inc` and `unicode_tables.inc` are generated compile-time data included by the tokenizer translation unit. The tokenizer API also has a virtual `Vocabulary` interface.

The existing report measured generated source include sizes of 1,833,539 B for `bert_mini_vocab.inc` and 136,901 B for `unicode_tables.inc`. These are text/source byte counts, not binary image, flash, RAM, or mapped-rodata sizes. The declarations are `static const`; actual ESP-IDF section placement must be confirmed from the linker map.

The directory contains no `CMakeLists.txt`, `idf_component.yml`, `component.mk`, `sdkconfig`, `Kconfig`, or PlatformIO manifest. Consequently, the following are **not verified**: the selected ESP-IDF release and C++ standard flags; available `libstdc++` implementation and `std::regex` completeness; exception/RTTI settings; global `operator new` routing; PSRAM allocator configuration; linker placement of the generated const arrays; and the eventual component source/include dependencies.

`std::regex` is a significant porting and resource risk in `clause_aware_rule_processor.cpp`, `candidate_intent_resolver.cpp`, and `execution_safety_gate.cpp`. C++11 syntax support on MinGW does not establish that the embedded toolchain implements the required regex operations with acceptable code size, stack, latency, or allocation behavior. These stages should be compiled and exercised on the pinned IDF toolchain before being accepted into a firmware component.

## Fixed object storage and dynamic retained capacity

The most recent workspace report measured these sizes on the 32-bit MinGW host. They are ABI-specific `sizeof` measurements, not ESP-IDF sizes. Object sizes below include container control objects and fixed arrays, but exclude their heap-owned backing storage.

| Object | Host `sizeof` | Storage included |
|---|---:|---|
| `RequestContext` | 47,092 B | All embedded results/workspaces and STL control objects |
| `TokenizerWorkspace` | 108 B | Seven vector/string control objects |
| `TokenizedInput` | 52 B | Four vector control objects |
| `PreparedInputs` | 68 B | Two non-owning `TensorView`s and status |
| Decoder `Result` | 2,264 B | 189 logits, decoded values, flags and distributions |
| Clause workspace / result | 2,312 / 5,964 B | Fixed match arrays; adjusted decoder copy and fixed traces |
| Resolver workspace / result | 33,096 / 3,088 B | Large fixed candidate trace and work arrays; result diagnostics |
| Gate workspace / decision | 28 / 112 B | String/vector control objects and scalar decision fields |

These measured components sum to 47,092 B. The largest fixed member is `candidate_resolver::Workspace`, including its 28,992-byte `CandidateTrace`; the resolver's separate fixed `Result` is another 3,088 B. A `RequestContext` therefore should not be an automatic local on a normal FreeRTOS task stack. The context must be deliberately placed in an appropriate static or heap region, constructed and destroyed correctly, and budgeted together with the task stack, inference runtime, model buffers, and other application state.

Host measurements of dynamic tokenizer workspace capacity after representative calls:

| Case | `cleaned` | `lowered` | `normalized` | Other workspace buffers | `retainedBytes()` |
|---|---:|---:|---:|---|---:|
| Warm short | 216 B | 216 B | 248 B | decoded 32 B; IDs 8 B; strings 32 B | 752 B |
| Maximum ASCII | 16,384 B | 16,384 B | 16,416 B | decoded 0 B; IDs 4 B; strings 32 B | 49,220 B |
| CJK-heavy | 16,384 B | 16,384 B | 16,416 B | decoded 4 B; IDs 4 B; strings 32 B | 49,224 B |
| Maximum single token | 16,384 B | 16,384 B | 16,416 B | decoded 16,384 B; IDs 4 B; encoded token 7,681 B; candidate 16 B | 73,269 B |
| All removed | 0 B | 0 B | 32 B | decoded 0 B; IDs 0 B; strings 32 B | 64 B |

These are capacity-payload reports from the host standard library; `std::string` accounting uses `capacity()+1` and can include inline small-string space. They are not actual ESP32 allocations. After range-based segment ownership, the tokenizer-only host profile reports 19 allocations / 9,712 B gross / 5,648 B peak call payload for a warm maximum-ASCII request, while retaining 49,220 B in the workspace. A warm maximum-single-token request retains 73,269 B. Returned `TokenizedInput` storage remains independently owned and adds allocations while the tokenizer result is live.

The tokenizer also has per-call allocations outside the reusable workspace:

- `splitAddedTokens()` constructs a `std::vector<InputSegment>` before token processing; the vector can grow with the count of added-token matches even when sequence truncation will stop tokenization early. Segment strings have been removed, but this vector remains.
- `TokenizedInput` builds `active_token_ids`, `input_ids` and `attention_mask` vectors, and `basic_tokens` plus its individual strings. The two fixed-width vectors each contain 96 `int64_t` elements (768 B of payload each when allocated); active IDs and diagnostics are separate allocations and may overlap with workspace growth.
- Normalization uses three distinct workspace vectors and can grow them. `cleaned.reserve()` counts a first pass; `lowered.reserve()` and `normalized.reserve()` are explicit reservations, but `normalized` may still grow when decomposition expands characters. Reallocation can temporarily retain both old and new backing blocks.
- WordPiece decodes into `decoded_chars`, reuses `wordpiece_ids`, and grows `encoded_token`/`candidate_piece`. Vocabulary lookup uses a `std::string` interface; custom vocabularies can themselves allocate.
- Errors from oversized input and vocabulary mismatch are explicit, but allocation failure handling is not. Standard-container `new` failure may throw `std::bad_alloc` or terminate depending on target exception configuration.

For a 4,096-byte input, the explicit input bound constrains input length, but it does not cap segment count to a small constant. As a code-derived upper-bound scenario, alternating a shortest configured added-token literal with ordinary bytes can produce over a thousand `InputSegment` entries before inference processing; vector capacity and bytes depend on the target STL growth policy and `sizeof(InputSegment)`. No such adversarial segment-count target profile is present. Do not treat the 4,096-byte input cap as a whole-pipeline memory bound.

## Allocation and lifetime map

1. `RequestContext` owns fixed arrays/results and reusable workspaces. Each mutable context is for one in-flight request; the header explicitly warns against sharing it concurrently.
2. The input `std::string` is owned by its caller and must outlive tokenization and later rule/gate calls. Segment byte offsets borrow it only for the synchronous tokenizer call.
3. Tokenizer scratch capacity persists across calls until `trimTo()` exceeds its configured budget or the workspace is destroyed. `reset()` clears sizes but deliberately retains capacity. `trimTo()` uses swap-with-empty for vector/string buffers; small-string inline capacity may remain.
4. `TokenizedInput` owns returned IDs, masks and diagnostic basic-token strings. `PreparedInputs` is a non-owning view into those arrays; it is valid only while the tokenized result remains alive and unmodified.
5. Decoder output is copied into `RequestContext`. Clause processing produces an adjusted prediction result. Resolver results borrow clause-adjusted predictions and resolver trace storage; both parent result and resolver workspace must remain alive until consumers finish.
6. Gate decision owns reason/unresolved/program vectors and dispatched intent string. Gate workspace retains its cleaned-text string capacity. Assignment/reuse may retain capacity, but no explicit aggregate trimming policy exists for the gate output vectors.
7. The context's maximum simultaneously live memory is therefore fixed context storage + retained tokenizer/gate buffers + live tokenization outputs + rule/resolver/gate temporaries and diagnostics + model/inference tensors and runtime. The current host reports cover selected C++ allocations but do not give the exact current ESP-IDF peak for this simultaneous set.

## Workspace retention, memory placement and concurrency

`TokenizerWorkspace::retainedBytes()` uses overflow-saturated capacity accounting; `trimTo()` clears all workspace buffers when the reported amount exceeds its budget. This is deterministic at the container level, but it is not a placement or allocator policy. The budget is caller-configured and the code does not set a target-specific default. A maximum-token request can leave 49–73 KB of host-reported tokenizer capacity resident in each workspace. Alternating request sizes can raise the retained high-water capacity. One workspace per simultaneous request multiplies that retention.

The gate workspace exposes an input text capacity (default 4,096 bytes) and reuses a string; it does not bound `Decision` vector/string capacity. Clause and resolver fixed arrays are embedded in their workspace objects, while their diagnostic results are fixed-size in this implementation. `std::regex` and its match data remain dynamic.

`RequestContext` can in principle be allocated in PSRAM if the board has usable PSRAM and the selected IDF enables it; that is **not verified here**. Standard `std::allocator` does not express “put this buffer in PSRAM” at the call site. Whether global `new` draws from internal SRAM, PSRAM, or a policy-selected heap depends on the pinned IDF configuration and integration. Large normalization vectors are CPU-only and do not themselves require DMA-capable RAM. However, model runtime input/output buffers may impose alignment, DMA, internal-memory, or contiguous-region requirements; the tokenizer's 8-byte-aligned `int64_t` vector storage is not proof of the stricter alignment a runtime may require. Keep runtime staging separate until those tensor requirements are known.

No maximum simultaneous `RequestContext` count is defined by this directory. The safe source-level assumption is one context per concurrent request and no shared mutable workspace. Establish a system concurrency policy before target sizing; two concurrent contexts double the fixed context and retained per-context buffers and multiply transient peaks. The immutable generated tables and stateless vocabulary object may be shared, subject to toolchain placement and thread-safety validation.

## Stack, integer widths and alignment

Existing MinGW `.su` measurements reported individual frames of 496 B for tokenizer-with-vocabulary, 432 B decoder, 800 B clause processor, 2,080 B resolver, and 4,592 B execution gate. These are host compiler figures, are from the pre-current-tokenizer ownership version, and are neither ESP-IDF frame sizes nor a combined nested call-chain measurement. The RequestContext must not be stack allocated; the gate frame is a particular concern for its task stack. Regex internals and ESP-IDF callback/logging layers can add deeper frames. Repeat `-fstack-usage` or equivalent analysis with the Xtensa toolchain and measure task high-water marks under worst-case scenarios.

The API uses `std::size_t` for lengths/capacities, `uint32_t` codepoints, `int32_t` token IDs, `int64_t` model input IDs, `float` logits and fixed-width decision masks. These types are appropriate in intent for a 32-bit target, but all sizes and `alignof` values must be rebuilt and checked with the target ABI. Existing overflow-safe capacity sums and subtraction-based segment bounds are good. Target-specific tests must check casts from input lengths, tensor dimensions and IDs and ensure array/mask indices remain within the compiled constants. No target alignment declaration exists for model runtime buffers.

## Target profiling methodology

Do not extrapolate the MinGW allocation tracker to ESP-IDF. The existing host profiler intercepts selected C++ `operator new`/`delete` calls and excludes direct C allocation paths, allocator overhead, fragmentation, stack and static placement. Use an ESP-IDF target harness with:

- `heap_caps_get_free_size()` and `heap_caps_get_largest_free_block()` before, during, and after each stage for `MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT`, PSRAM-capable heaps, and the actual allocation capability used by each component.
- `heap_caps_get_minimum_free_size()` around isolated stages and full scenarios. Capture both aggregate free space and largest contiguous block; a sufficient total free count does not guarantee a large contiguous allocation.
- `heap_caps_get_info()` or the pinned IDF's equivalent to track per-capability totals and fragmentation. Check each requested allocation region explicitly; do not infer the region from free-heap totals.
- FreeRTOS `uxTaskGetStackHighWaterMark()` for tokenizer-only and full-pipeline tasks, using the IDF-reported unit correctly; record task stack size, minimum remaining watermark and any overflow/guard diagnostics. Exercise the actual task affinity/priority and logging path.
- Instrumented allocator wrappers or per-stage snapshots with a stable context tag, while ensuring the instrumentation itself does not allocate inside the measured interval. Preserve cold initialization separately from warmed calls and report baseline, peak, minimum and post-call retained capacity.
- Exact input scenarios listed below, plus repeated and alternating requests. Run single-context and maximum intended concurrency. Measure the actual ESP-DL/runtime tensors and BERT inference buffers in addition to synthetic model outputs.
- Build ID, IDF version, compiler version/flags, `sdkconfig`, board/PSRAM configuration, linker map, region placement, and test input hashes alongside results.

Use `heap_caps_malloc()` or a reviewed allocator adapter only where explicit region control is required. If custom STL allocators are introduced, verify allocator propagation, move/copy behavior, deallocation pairing, alignment, and all container types; do not globally redirect `new` to PSRAM without auditing every dependency. If the final model runtime requires internal/DMA buffers, allocate a small explicit staging area and copy from tokenizer output as required by its documented tensor contract.

## Planned target scenarios and evidence needed

| Scenario | What it stresses | Target measurements |
|---|---|---|
| Short natural-language request | Normal path, regex and diagnostics | Cold/warm allocations, latency, per-region free/largest-block deltas, task stack watermark |
| Maximum 4,096-byte input | Normalization growth, segment scan, outputs | Peak and retained heap by capability; maximum segment count; failure behavior |
| CJK-heavy input | Cleaning expansion and normalization vectors | Internal/PSRAM placement, peak during simultaneous vector capacities |
| Malformed UTF-8 | Decoder progress and errors | Correct output, no overread, allocation and stack behavior |
| Maximum single-token input | Decoded/encoded scratch and `[UNK]` path | Retained workspace per buffer, output diagnostic allocation, latency |
| Repeated requests with same workspace | Reuse/retention | Cold versus warm allocation count, retained capacity, post-trim behavior |
| Alternating short and maximum requests | High-water retention and fragmentation | Free/largest block after every call, capability-specific peak and retained capacity |
| Full tokenizer-to-safety pipeline | Overlapping stages, resolver/gate regex and outputs | Full concurrency peak, stage timing, total/task stack watermarks, capability exhaustion/failure path |

The full-pipeline test must use the real IDF allocations and runtime boundaries. Existing host synthetic logits validate post-tokenization behavior only; they do not include BERT inference, ESP-DL tensor allocation, firmware serialization, or actual task scheduling.

## Prioritized implementation plan

1. **Pin target facts first:** identify the exact ESP32-S3 N32R16 board/module, ESP-IDF and compiler version, PSRAM mode/size, memory capabilities, task topology, and model runtime tensor alignment/placement requirements. Add a minimal target component/build manifest without changing behavior.
2. **Compile and test the unmodified core on target toolchain:** verify C++11 STL coverage, especially `std::regex`, exceptions/RTTI settings, const table placement, standard allocator behavior, `sizeof`/`alignof`, and linker-map RAM/flash totals. Treat regex support or unacceptable cost as a blocker to resolve before application integration.
3. **Place fixed request storage deliberately:** avoid task-stack allocation for the 47 KB aggregate. Select static or heap/PSRAM placement with correct construction/destruction and verify internal-RAM headroom. Define maximum simultaneous contexts.
4. **Make allocation regions explicit where needed:** route only approved CPU scratch buffers to PSRAM; retain runtime-constrained tensors in the required region. Add failure-aware allocation handling and stage-specific allocation accounting. Review the `std::regex` runtime separately because ordinary vector/string allocator changes will not control every regex internal allocation.
5. **Run target profiling on the planned cases:** capture heap capability snapshots, largest free block, retained workspace capacity, cold/warm deltas, full-pipeline peak, and task stack high-water. Use adversarial maximum inputs and maximum concurrency before choosing any limits.
6. **Set memory budgets and acceptance thresholds from target evidence:** include model weights, ESP-DL activations/tensors, request contexts, retained scratch, network/serialization buffers, task stacks, fragmentation reserve, and other firmware services. Only after those measurements should hardware integration move beyond the tokenizer/core smoke stage.

## Evidence inspected

- `request_context.hpp`, `wordpiece_tokenizer.hpp/.cpp`, `model_tensor_preparation.hpp/.cpp`
- `output_decoder.hpp/.cpp`, `clause_aware_rule_processor.hpp/.cpp`, `candidate_intent_resolver.hpp/.cpp`, `execution_safety_gate.hpp/.cpp`, `washer_command_core.hpp/.cpp`
- `bert_mini_vocab.inc`, `unicode_tables.inc`
- `memory_refactor_report.md`, `tokenizer_workspace_implementation_report.md`, `segment_ownership_implementation_report.md`
- `tests/memory_profile_runner.cpp`, `tests/allocation_tracker.hpp`, `tools/profile_memory.py`, and the embedded-core test/build-file inventory

No ESP-IDF build, target memory measurement, or hardware test was performed. This report creates no claim that the tokenizer, full C++ policy pipeline, or proposed ESP-DL model currently fits or is compatible with the target.
