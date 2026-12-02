# ESP-IDF toolchain compatibility report

**Date:** 2026-11-11  
**Project:** Experiment 3D.6 embedded core  
**Target under test:** ESP32-S3 (`esp32s3`), with N32R16V-specific configuration not yet available  
**Scope:** Toolchain discovery, dependency audit, and isolated compile/link experiment. No production source, firmware, or build configuration was modified. No board was flashed or executed.

## Summary

**Compile/link status: PASS for the seven production C++ translation units in a temporary ESP-IDF v5.5.5 project targeting ESP32-S3, with C++11 explicitly selected.** All seven compiled and linked with `-fno-exceptions`, `-fno-rtti`, `-Wall -Wextra -Werror -pedantic`. A separate Xtensa compile of the standalone `test_washer_command_core.cpp` also passed. The complete policy call chain was referenced by the temporary `app_main()` so the linker had to resolve tokenizer, decoder, clause rules, candidate resolver, execution gate, and command-core symbols. `std::regex` was compiled and linked successfully.

This does **not** establish runtime regex behavior, target heap/stack fit, PSRAM placement, board readiness, ESP-DL compatibility, or physical hardware operation. The available configured ESP-IDF projects target classic ESP32, not ESP32-S3. The isolated ESP32-S3 build used a generic default configuration with PSRAM disabled and 2 MB flash; it is a toolchain compatibility experiment, not an N32R16V board build.

## Environment discovery

Tools are installed under `D:\HAVELLS-PROJ\SLM\.espressif\v5.5.5`, although `idf.py`, CMake, Ninja, and Xtensa executables were not on the interactive shell `PATH`.

| Tool | Discovered version / evidence |
|---|---|
| ESP-IDF | **v5.5.5** (`idf.py --version` using its configured Python environment) |
| Xtensa compiler | **GCC 14.2.0**, crosstool-NG `esp-14.2.0_20260121`; executable `xtensa-esp32s3-elf-g++` |
| CMake | **3.30.2** |
| Ninja | **1.12.1** |
| IDF Python environment | `idf5.5_py3.13_env`, Python **3.13.7** |

Invoking `idf.py` using the ambient system Python initially failed because `esp_idf_monitor` was missing. Setting `IDF_PATH`, `IDF_TOOLS_PATH`, `IDF_PYTHON_ENV_PATH`, and `PYTHON` to the installed IDF v5.5.5 environment resolved this; the IDF command then ran successfully. This was an environment-selection issue, not a missing ESP-IDF installation.

### Existing project configuration

Existing build caches and `sdkconfig` files were found for `SLM/esp32_llm_test/esp32_llm_runtime` and `SLM/esp32_tflite_test`. Both report `IDF_TARGET="esp32"`, not `esp32s3`; their checked-in configurations select 2 MB / 4 MB flash respectively and disable SPIRAM, C++ exceptions, and RTTI. They do not establish the N32R16V configuration.

Project documentation identifies the intended module as ESP32-S3-WROOM-2 **N32R16V**, with 32 MB flash and 16 MB octal PSRAM. That is repository documentation, not a board-specific `sdkconfig`, linker map, or physical-device observation. No N32R16V ESP-IDF project configuration was found under the audited project.

## Isolated ESP32-S3 build experiment

A temporary ESP-IDF project was created under the operating system temporary directory, outside the production source tree. Its `main` component referenced the existing core files by absolute source path. It included the following production translation units:

- `wordpiece_tokenizer.cpp`
- `model_tensor_preparation.cpp`
- `output_decoder.cpp`
- `clause_aware_rule_processor.cpp`
- `candidate_intent_resolver.cpp`
- `execution_safety_gate.cpp`
- `washer_command_core.cpp`

The component build applied `-std=c++11 -Wall -Wextra -Werror -pedantic`. The generated compile command also contained IDF's default `-std=gnu++2b`, but the experiment's final `-std=c++11` occurred later in the command and therefore selected C++11 for these component sources. `sdkconfig` disabled `CONFIG_COMPILER_CXX_EXCEPTIONS` and `CONFIG_COMPILER_CXX_RTTI`; the effective compile flags included `-fno-exceptions` and `-fno-rtti`.

**Build and link: PASS.** All seven production files compiled; the ELF linked; IDF generated an ESP32-S3 image. The compiler log contained no core compiler warning/error and no unresolved symbol. The standalone test translation unit `test_washer_command_core.cpp` also compiled with the same target compiler, C++11, no exceptions/RTTI, and warnings as errors; it was not linked into the IDF app.

The probe `sdkconfig` selected `CONFIG_IDF_TARGET="esp32s3"`, left `CONFIG_SPIRAM` disabled, and defaulted to 2 MB flash. The default application partition was 1 MB. The resulting generic probe binary was **0xFD1A0 bytes (1,036,704 B)** and IDF reported **0x2E60 bytes (~11.8 KB, 1%)** left in that default app partition. This warning reflects the generic probe partition and default IDF configuration; it is not a prediction of N32R16V fit. The actual target's flash size and application partition must be set in its own project configuration.

### Object and image measurements

`xtensa-esp32s3-elf-size` measurements for the target-built core object files (text/data/bss/total bytes):

| Object | Text | Data | BSS | Total |
|---|---:|---:|---:|---:|
| `wordpiece_tokenizer.cpp.obj` | 532,298 | 8 | 16 | 532,322 |
| `clause_aware_rule_processor.cpp.obj` | 55,291 | 516 | 1,068 | 56,875 |
| `candidate_intent_resolver.cpp.obj` | 66,204 | 516 | 1,044 | 67,764 |
| `execution_safety_gate.cpp.obj` | 69,329 | 512 | 764 | 70,605 |
| `output_decoder.cpp.obj` | 4,429 | 0 | 0 | 4,429 |
| `model_tensor_preparation.cpp.obj` | 766 | 0 | 0 | 766 |
| `washer_command_core.cpp.obj` | 3,132 | 0 | 0 | 3,132 |

The tokenizer object is large chiefly because it includes the generated vocabulary and Unicode tables. These per-object figures include target compiler code/read-only sections as categorized by `size`; they are not a forecast of final linked application flash after configuration, garbage collection, linker placement, or model/runtime additions.

For the entire IDF probe ELF, `idf.py size` reported: Flash Data `.rodata` **598,732 B**; Flash Code `.text` **366,262 B**; DIRAM **64,819 B** (`.text` 42,099 B, `.data` 12,816 B, `.bss` 9,904 B); IRAM **16,384 B** (including vectors); total image **1,036,581 B**. These figures include selected ESP-IDF components and the probe, not just the core. The generated tables were linked as read-only data in this configuration; their exact standalone contribution to final flash was not measured separately.

### Target ABI fixed object sizes

An additional temporary translation unit was compiled by the same Xtensa compiler, and `xtensa-esp32s3-elf-nm -S` reported the sizes below. These are compile-time target ABI sizes, not runtime memory-availability measurements.

| Type | ESP32-S3 compiler size |
|---|---:|
| `RequestContext` | 47,092 B |
| `TokenizerWorkspace` | 108 B |
| `TokenizedInput` | 52 B |
| `PreparedInputs` | 68 B |
| Decoder `Result` | 2,264 B |
| Clause workspace / result | 2,312 / 5,964 B |
| Resolver workspace / result | 33,096 / 3,088 B |
| Gate workspace / decision | 28 / 112 B |

These match the previous 32-bit MinGW measurements. The aggregate excludes all backing allocations owned by vectors and strings. The 47,092-byte object must not be placed on an ordinary task stack; the target compile does not establish that it can fit in internal SRAM or PSRAM under a real application workload.

## Dependency compatibility matrix

| Area | Result | Evidence / limitation |
|---|---|---|
| C++11 source compatibility | **PASS (compile)** | All seven production translation units compiled with final `-std=c++11`; standalone command-core test TU compiled too. |
| ESP-IDF v5.5.5 / ESP32-S3 toolchain compile | **PASS** | Isolated `idf.py build`, `IDF_TARGET=esp32s3`, Xtensa GCC 14.2.0. |
| Standard headers and STL containers | **PASS (compile/link)** | `string`, `vector`, algorithm, numeric, C string/math/C stdlib headers used by the core compiled and linked. Allocation behavior under target runtime was not exercised. |
| `std::regex` in clause rules, resolver, execution gate | **PASS (compile/link); runtime NOT VERIFIED** | All three translation units compiled and the complete call chain linked against the selected target `libstdc++`. No board/runtime regex tests, heap profile, latency bound, or worst-case matching bound was measured. Matching and `std::sregex_iterator`/match objects can allocate. |
| Exceptions | **PASS with exceptions disabled** | `-fno-exceptions` and IDF `CONFIG_COMPILER_CXX_EXCEPTIONS` disabled; source has no explicit `try`, `catch`, or `throw`. Allocation and regex error handling under no-exception runtime remains a risk; no recoverable `std::bad_alloc` handling is present. |
| RTTI | **PASS with RTTI disabled** | `-fno-rtti`; no `dynamic_cast` or `typeid` found. The virtual `Vocabulary` interface compiles without RTTI. |
| Global `new`/`delete` | **LINK PASS; runtime region NOT VERIFIED** | Link map resolves `operator new/delete` from the target `libstdc++.a`; core defines no global override. IDF v5.5.5 `newlib/src/heap.c` maps `malloc()` to `heap_caps_malloc_default()`. In this probe SPIRAM was disabled. Exact behavior changes with IDF heap configuration and `heap_caps_malloc_extmem_enable()` threshold; no per-container capability policy exists. |
| Standard allocator / PSRAM | **NOT VERIFIED for N32R16V** | Core containers use default `std::allocator`. The probe had no PSRAM enabled; no allocation was observed on external RAM. Source inspection of IDF heap code shows default allocation is capability-policy controlled, not a core-level placement guarantee. |
| Generated includes and constant tables | **PASS (compile/link)** | Both generated `.inc` files were included through `wordpiece_tokenizer.cpp`; tokenizer object and final read-only sections were produced. Actual N32R16V linker placement/configuration remains unverified. |
| POSIX, desktop-only or custom compiler dependencies | **No direct dependency found** | Core source uses standard C++/C library APIs and no direct POSIX, Windows, filesystem, or desktop runtime API. ESP-IDF itself supplies platform feature macros and library configuration. |

## `std::regex`, global allocation, and failure behavior

The Xtensa v5.5.5 toolchain includes a `libstdc++` built for the ESP32-S3 `no-rtti` configuration. The isolated build confirms that the source's C++11 regex syntax and referenced regex library symbols compile and link with exceptions disabled. It does **not** establish that regex construction, matching, capture extraction, or iteration executes correctly on physical hardware under the intended input corpus, nor that allocation and stack use are acceptable. Existing match/diagnostic code also creates temporary strings and regex match results; these require target runtime profiling.

The core does not define global `operator new`/`delete` and does not supply custom allocators. The link map uses the toolchain's standard `new_op`/`del_op` implementations. IDF v5.5.5's `newlib/src/heap.c` maps C `malloc`/`realloc`/`free` to the capability heap; `heap_caps_malloc_default()` is configured by the heap capability policy. In the inspected IDF source, its default path is internal-only unless external allocation is enabled via the configured threshold behavior. The probe had `CONFIG_SPIRAM` unset, so its link and image say nothing about N32R16V PSRAM use. A production decision must inspect the exact board `sdkconfig` and verify where C++ allocator-backed vectors/strings land.

With exceptions disabled, allocator exhaustion does not become a normal tokenizer `Error`; there is no surrounding recovery contract. Some IDF heap failure paths abort/panic, and standard-library failure paths depend on the target library implementation. The system must define safe failure behavior before a memory-constrained full pipeline is used.

## Remaining blockers

1. No checked-in ESP32-S3 N32R16V project configuration: target-specific flash size/partition, octal PSRAM mode, PSRAM heap registration/use, CPU/clock, compiler options, and component dependencies remain unspecified.
2. Compile/link success is not runtime validation. In particular, regex correctness/resource behavior and no-exception allocation-failure behavior are unverified.
3. No target allocator instrumentation, target stack high-water data, concurrency policy, full-pipeline runtime test, or hardware is available.
4. `RequestContext` is 47,092 B before any dynamically retained storage. Its lifetime and region must be explicit; one copy per concurrent request multiplies fixed and retained cost.
5. The generic probe's 1 MB application partition is nearly full. This is not the requested module's partition configuration, but it proves a real project needs a deliberate flash/partition configuration before treating image size as acceptable.
6. The source's standard `vector`/`string` allocations have no internal-vs-PSRAM contract; tensor-runtime alignment and any DMA/internal-memory requirements remain separate.
7. This experiment excludes BERT inference, ESP-DL runtime dependencies, model loading, firmware transport, and actuator integration.

## Recommended next step

Create a dedicated **N32R16V-targeted ESP-IDF component configuration** using the discovered v5.5.5 toolchain, without changing policy behavior. Pin the board/module configuration and `sdkconfig` first; verify PSRAM initialization and the actual default `new` allocation region; add a target-only compile/runtime test that exercises `std::regex` against the shared parity corpus with exceptions/RTTI matching the intended firmware settings; capture target linker sections, heap capability minima/largest blocks, and FreeRTOS stack high-water for tokenizer and full policy stages. Only then decide whether allocator abstraction or regex changes are required. Do not proceed to full firmware integration based solely on this successful generic compile/link.

## Exact artifact/file scope

Only this report was created in the repository:

- `SLM/experiments/experiment_3d_6_revision/embedded_core/esp_idf_toolchain_compatibility_report.md`

The temporary project, build directory, image, compile database, and map file were isolated under the operating system temporary directory. No production or firmware source was changed, and no image was flashed.
