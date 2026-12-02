# Tokenizer workspace implementation report

**Date:** 2026-11-11  
**Scope:** Caller-owned reusable tokenizer scratch, integration with `RequestContext`, ownership/reset tests, and host allocation profiling. No ordinary `InputSegment` ownership optimization, model change, tokenizer asset change, or Greek final-sigma change was made.

## Implementation

Added `TokenizerWorkspace` with retained scratch for normalization (`cleaned`, `lowered`, `normalized`), WordPiece codepoints and IDs, and token/candidate strings. The existing normalization stages remain separate and in the same operation order. Normalization fills the workspace's `normalized` vector and `basicTokenize()` consumes it synchronously by const reference. The vector is not modified until the segment callback has completed.

WordPiece scratch is reused, while `TokenizedInput` owns copies of all returned IDs, `basic_tokens`, padded IDs and masks. Reusing or trimming the workspace therefore cannot mutate an already returned result. `reset()` clears logical sizes but retains capacity; `trimTo()` clears and uses swap-with-empty when the reported capacity exceeds its budget. Capacity accounting saturates on `size_t` overflow. The reported string capacity includes `capacity()+1`; on implementations with small-string optimization this may count inline storage, so it is a conservative capacity estimate rather than exact heap bytes.

Added workspace-taking overloads while preserving the two original overloads. Legacy overloads delegate through a temporary workspace, preserving source compatibility but not warm-call reuse. Added one workspace member to `RequestContext` and changed its pipeline processing to use that retained workspace. No static mutable workspace was added.

The allocation tracker now keeps global live requested bytes across measurement epochs. `begin()` resets per-epoch counters but preserves live state, recording the epoch-start baseline. Reports include per-epoch allocation/peak values, total live at snapshot, total-live peak, and peak increase over the epoch baseline. Workspace capacities are reported per buffer so retained storage is visible even when allocated before an epoch.

## Validation

- Python/C++ tokenizer parity: **11/11 tests passed**, including existing shared tokenizer/tensor goldens, Unicode and malformed UTF-8 cases, maximum ASCII/CJK inputs and input-limit rejection.
- Workspace-specific ownership/reset/trim/error/compatibility test: **1/1 passed**. It retained request A, reused the same workspace for request B, checked all result fields remained unchanged, checked independent workspaces, reset capacity retention, early vocabulary/input errors, trimming, and legacy overloads.
- Profiler regression test: **1/1 passed**. It checks workspace capacity visibility, warm versus cold allocation behavior, and total-live baseline reporting.
- Final profiler: **3 independent repetitions passed**, identical for every reported metric. Compiler: MinGW GCC 6.3.0, C++11, `-Wall -Wextra -Werror -pedantic`, static libstdc++/libgcc. Instrumentation self-test: **PASS**.
- RequestContext and tokenizer workspace sizes on this 32-bit host: **47,092 B** and **108 B**, respectively. Prior RequestContext size was 46,984 B; the 108-byte increase is the workspace's container/string object headers. Dynamic retained buffers are not part of `sizeof`.
- No hardware or ESP-IDF validation was performed.

## Cold versus warm allocations

The following are one-call tokenizer epochs from the final three-repetition profile. Allocation/gross/peak values are per call. `Peak total live delta` is the increase over the epoch-start global live payload and includes any pre-existing workspace memory in the absolute total-live figure. Host values represent intercepted C++ `operator new` requested payload only.

| Input | Cold allocations | Cold gross | Cold epoch peak | Cold largest | Warm allocations | Warm gross | Warm epoch peak | Warm largest | Retained workspace after call |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Short | 24 | 3,422 B | 2,855 B | 768 B | 15 | 2,670 B | 2,135 B | 768 B | 752 B |
| Maximum ASCII | 25 | 67,110 B | 58,949 B | 16,416 B | 21 | 17,922 B | 9,761 B | 4,097 B | 49,220 B |
| CJK-heavy | 26 | 67,114 B | 58,953 B | 16,416 B | 21 | 17,922 B | 9,761 B | 4,097 B | 49,224 B |
| All removed | 8 | 9,818 B | 8,234 B | 4,097 B | 7 | 9,786 B | 8,234 B | 4,097 B | 64 B |

For maximum ASCII, warm gross requested bytes fell by 49,188 B versus its cold call; allocation count fell by four. CJK-heavy gross fell by 49,192 B and allocation count by five. The retained workspace remains live and is reported separately; warm per-epoch peak alone would not describe total memory use.

The legacy no-workspace maximum-ASCII baseline from the preceding audit was 119 allocations, 67,486 B gross, 53,321 B epoch peak and 16,416 B largest request. The new cold-workspace profile has fewer aggregate allocations and slightly lower gross bytes, but its epoch peak is higher because scratch buffers remain live while output structures are built. Warm maximum ASCII makes fewer allocations and lowers per-epoch new-live payload, while retaining roughly 49.2 KB of scratch. These figures come from separate profiler versions/epochs; the live-total absolute numbers should not be compared across versions as total process heap.

## Retained capacity by buffer

Each value is buffer capacity payload after the call. String values use `capacity()+1`, so may include implementation-defined inline storage. Repeated-run minimum and maximum were identical.

| Buffer | Warm short | Warm maximum ASCII | Warm CJK-heavy | Warm all removed | Alternating workload high-water |
|---|---:|---:|---:|---:|---:|
| `cleaned` | 216 B | 16,384 B | 16,384 B | 0 B | 16,384 B |
| `lowered` | 216 B | 16,384 B | 16,384 B | 0 B | 16,384 B |
| `normalized` | 248 B | 16,416 B | 16,416 B | 32 B | 16,416 B |
| `decoded_chars` | 32 B | 0 B | 4 B | 0 B | 32 B |
| `wordpiece_ids` | 8 B | 4 B | 4 B | 0 B | 8 B |
| `encoded_token` | 16 B | 16 B | 16 B | 16 B | 16 B |
| `candidate_piece` | 16 B | 16 B | 16 B | 16 B | 16 B |
| **Reported `retainedBytes()`** | **752 B** | **49,220 B** | **49,224 B** | **64 B** | **49,256 B** |

Workspace object storage is 108 B in this host build and is reported separately from backing capacities. At the all-removed case, empty normalization stages retain no large vectors; `normalized` retains its initial eight-codepoint reserve (32 B). Small-string inline capacities explain why the string capacity estimate remains 32 B even with empty strings.

## Repeated-call and total-live results

- **Same-size short request, 20 calls:** 300 allocations total, 53,400 B gross total (**15 allocations / 2,670 B per call**), 4,183 B peak current-epoch live payload, 752 B final workspace capacity. The 4,183 B peak covers overlapping per-call result construction and is distinct from retained workspace baseline.
- **Alternating short, maximum ASCII, CJK-heavy and all-removed, 20 calls:** 323 allocations total (16.15 average per call), 290,684 B gross total (14,534.2 B average per call), 64,577 B peak current-epoch live payload, 63,897 B increase over the epoch-start global live baseline, and 49,256 B final workspace capacity. Maximum-size scratch growth occurs during this epoch; old and new backing blocks can overlap during vector growth.
- **Warm maximum ASCII:** epoch start already included 49,188 B of vector backing capacity (the `retainedBytes()` estimate is 49,220 B including WordPiece/string scratch). Total-live peak was 418,763 B versus 409,002 B at epoch start; the increase was 9,761 B. This explicitly counts pre-existing workspace allocation in total-live accounting.
- The 3-run profiler reported identical min/max values for all cases.

## Backward compatibility and behavior

Both original overloads remain available and were exercised. They construct a local workspace and return the same owned result contract. Callers must opt into the workspace overload to retain capacity between calls. The C++ tokenizer's existing contextual Greek final-sigma behavior remains untouched; no Python fixture or expected output was changed.

## Remaining risks and limitations

- A workspace retains high-water capacity until `trimTo()` or destruction. One maximum-size request causes approximately 49 KB of normalization vector capacity to remain resident in this host measurement; multiple concurrent `RequestContext` instances multiply this retained amount.
- `trimTo()` is intentionally coarse: if the estimated aggregate exceeds budget, it releases all scratch backing buffers. C++11 small-string inline storage cannot be released and may leave a nonzero `retainedBytes()` estimate after trimming.
- Workspace is mutable and not thread-safe. Use one per concurrent call/context or serialize externally.
- `TokenizedInput` outputs still allocate independently; ordinary `InputSegment` strings remain copied as before.
- Host instrumentation excludes allocator metadata, fragmentation, stack, static storage, direct C allocator calls and runtime allocations not routed through wrapped C++ `operator new`. `peak_total_live_bytes` includes only intercepted payload from this process. No ESP32-S3/ESP-IDF memory conclusion follows.
- Reusable C++ workspace changes allocation timing and retained memory; exact memory placement and behavior under target allocation capabilities remain unverified until the ESP-IDF integration stage.

## Files changed

- `SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.hpp`
- `SLM/experiments/experiment_3d_6_revision/embedded_core/wordpiece_tokenizer.cpp`
- `SLM/experiments/experiment_3d_6_revision/embedded_core/request_context.hpp`
- `SLM/experiments/experiment_3d_6_revision/embedded_core/tests/allocation_tracker.hpp`
- `SLM/experiments/experiment_3d_6_revision/embedded_core/tests/memory_profile_runner.cpp`
- `SLM/experiments/experiment_3d_6_revision/embedded_core/tools/profile_memory.py`
- `SLM/experiments/experiment_3d_6_revision/embedded_core/tests/tokenizer_workspace_runner.cpp`
- `SLM/experiments/experiment_3d_6_revision/embedded_core/tests/test_tokenizer_workspace.py`
- `SLM/experiments/experiment_3d_6_revision/embedded_core/tests/test_memory_profiler.py`
- `SLM/experiments/experiment_3d_6_revision/embedded_core/tokenizer_workspace_implementation_report.md`
