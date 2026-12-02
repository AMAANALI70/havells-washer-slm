#!/usr/bin/env python3
"""Build and run the MinGW linker-wrapped embedded-core allocation profiler.

The executable instruments ordinary scalar/array C++ new/delete calls from the
application and statically linked libstdc++/libgcc. It does not instrument
direct malloc/calloc/realloc/free calls or allocator metadata. Output is JSON on
stdout; all build products are created in a temporary directory.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path


CORE = Path(__file__).resolve().parents[1]
WRAPPED = ["_Znwj", "_Znaj", "_ZnwjRKSt9nothrow_t", "_ZnajRKSt9nothrow_t",
           "_ZdlPv", "_ZdaPv", "_ZdlPvj", "_ZdaPvj",
           "_ZdlPvRKSt9nothrow_t", "_ZdaPvRKSt9nothrow_t"]
FLAGS = ["-std=c++11", "-O2", "-Wall", "-Wextra", "-Werror", "-pedantic",
         "-static-libstdc++", "-static-libgcc"]
SOURCES = [
    CORE / "tests/memory_profile_runner.cpp",
    CORE / "wordpiece_tokenizer.cpp",
    CORE / "model_tensor_preparation.cpp",
    CORE / "output_decoder.cpp",
    CORE / "clause_aware_rule_processor.cpp",
    CORE / "candidate_intent_resolver.cpp",
    CORE / "execution_safety_gate.cpp",
]
STACK_TARGETS = {
    "tensor_preparation": "washer::model_input::PreparedInputs washer::model_input::prepare",
    "decoder": "washer::output_decoder::Result washer::output_decoder::decode",
    "clause_processor": "washer::clause_rules::apply(",
    "candidate_resolver": "washer::candidate_resolver::resolve(",
    "execution_gate": "washer::execution_safety::Decision washer::execution_safety::evaluate(const washer::execution_safety::Input&,",
}


def run(args: list[str], *, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, cwd=cwd, check=True, capture_output=True, text=True)


def stack_report(compiler: str, build_dir: Path) -> dict[str, int | None]:
    found: dict[str, int | None] = {name: None for name in STACK_TARGETS}
    found["tokenizer_with_vocabulary"] = None
    found["tokenizer_builtin_vocabulary"] = None
    sources = [CORE / "wordpiece_tokenizer.cpp", CORE / "model_tensor_preparation.cpp",
               CORE / "output_decoder.cpp", CORE / "clause_aware_rule_processor.cpp",
               CORE / "candidate_intent_resolver.cpp", CORE / "execution_safety_gate.cpp"]
    for source in sources:
        obj = build_dir / (source.stem + "_stack.o")
        run([compiler, *FLAGS[:6], "-fstack-usage", "-I", str(CORE), "-c", str(source), "-o", str(obj)])
        for usage_file in build_dir.glob(source.stem + "_stack.su"):
            for line in usage_file.read_text(errors="replace").splitlines():
                if "washer::tokenizer::tokenize(" in line:
                    fields = line.split("\t")
                    if len(fields) >= 2:
                        key = "tokenizer_with_vocabulary" if "Vocabulary" in line else "tokenizer_builtin_vocabulary"
                        found[key] = int(fields[-2])
                for name, needle in STACK_TARGETS.items():
                    if needle in line:
                        fields = line.split("\t")
                        if len(fields) >= 2:
                            found[name] = int(fields[-2])
    return found


def variability(runs: list[dict]) -> dict:
    keys = ["allocations", "deallocations", "gross_allocated_bytes", "gross_freed_bytes",
            "peak_live_requested_bytes", "live_at_snapshot_bytes", "gross_wrapper_header_bytes",
            "peak_wrapper_header_bytes_live", "wrapper_header_live_at_snapshot_bytes",
            "peak_live_forwarded_bytes", "largest_request_bytes"]
    out = {"warmed_stage_samples": {}, "complete_pipeline_warmed": {},
           "one_context_100_mixed_requests": {}, "maximum_input_complete_pipeline": {}}
    stage_names = list(runs[0]["warmed_stage_samples"])
    for stage in stage_names:
        out["warmed_stage_samples"][stage] = {}
        for metric in keys:
            samples = [entry["warmed_stage_samples"][stage][metric] for entry in runs]
            out["warmed_stage_samples"][stage][metric] = {"min": min(samples), "max": max(samples)}
    out["maximum_input_tokenizer"] = {}
    for metric in keys:
        samples = [entry["maximum_input_tokenizer"][metric] for entry in runs]
        out["maximum_input_tokenizer"][metric] = {"min": min(samples), "max": max(samples)}
    for section in ("cjk_input_tokenizer", "all_removed_tokenizer"):
        out[section] = {}
        for metric in keys:
            samples = [entry[section][metric] for entry in runs]
            out[section][metric] = {"min": min(samples), "max": max(samples)}
    for section in ("complete_pipeline_warmed", "one_context_100_mixed_requests",
                    "maximum_input_complete_pipeline"):
        for metric in keys:
            samples = [entry[section][metric] for entry in runs]
            out[section][metric] = {"min": min(samples), "max": max(samples)}
    out["workspace_profiles"] = {}
    profile_names = ("same_size_20_calls", "alternating_20_calls")
    for section in ("cold_first_call", "warm_repeated"):
        for profile in runs[0]["workspace_profiles"][section]:
            profile_names += (section + "." + profile,)

    def workspace_record(entry: dict, profile_name: str) -> dict:
        if "." not in profile_name:
            return entry["workspace_profiles"][profile_name]
        section, case_name = profile_name.split(".", 1)
        return entry["workspace_profiles"][section][case_name]

    for profile_name in profile_names:
        out["workspace_profiles"][profile_name] = {"stats": {}, "workspace_capacity": {}}
        for metric in keys + ["live_at_epoch_start_bytes", "peak_total_live_bytes",
                              "peak_total_live_delta_bytes", "total_live_at_snapshot_bytes"]:
            samples = []
            for entry in runs:
                record = workspace_record(entry, profile_name)
                samples.append(record["stats"][metric])
            out["workspace_profiles"][profile_name]["stats"][metric] = {
                "min": min(samples), "max": max(samples)}
        capacity_keys = list(runs[0]["workspace_profiles"]["cold_first_call"]["short"]["workspace_capacity"])
        for capacity_key in capacity_keys:
            samples = []
            for entry in runs:
                record = workspace_record(entry, profile_name)
                samples.append(record["workspace_capacity"][capacity_key])
            out["workspace_profiles"][profile_name]["workspace_capacity"][capacity_key] = {
                "min": min(samples), "max": max(samples)}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repetitions", type=int, default=3)
    options = parser.parse_args()
    if options.repetitions < 1 or options.repetitions > 20:
        parser.error("--repetitions must be between 1 and 20")
    compiler = shutil.which("g++")
    objdump = shutil.which("objdump")
    if not compiler or not objdump:
        raise SystemExit("g++ and objdump are required for the MinGW linker-wrapped profiler")

    with tempfile.TemporaryDirectory(prefix="exp3d6-memory-profile-") as temporary:
        build_dir = Path(temporary)
        executable = build_dir / "memory_profile.exe"
        link_args = [f"-Wl,--wrap={symbol}" for symbol in WRAPPED]
        run([compiler, *FLAGS, "-I", str(CORE), *map(str, SOURCES), *link_args, "-o", str(executable)])
        imports = run([objdump, "-p", str(executable)]).stdout
        if re.search(r"lib(?:stdc\+\+|gcc_s)[^\s]*\.dll", imports, re.IGNORECASE):
            raise SystemExit("static runtime verification failed: executable imports a C++ runtime DLL")

        version = run([compiler, "--version"]).stdout.splitlines()[0]
        target = run([compiler, "-dumpmachine"]).stdout.strip()
        samples = []
        for _ in range(options.repetitions):
            sample = json.loads(run([str(executable)]).stdout)
            if sample.get("instrumentation_self_test") != "PASS":
                raise SystemExit("allocation instrumentation self-test failed")
            samples.append(sample)

        result = {
            "compiler": version,
            "target": target,
            "flags": FLAGS + link_args,
            "runtime": "MinGW CRT with statically linked libstdc++ and libgcc",
            "instrumentation": {
                "method": "GNU ld --wrap of scalar/array operator new/delete symbols; forwarding to the real runtime operators with an aligned private size header",
                "counted": ["throwing and nothrow scalar/array new", "unsized scalar/array delete", "sized scalar/array delete", "nothrow scalar/array delete"],
                "not_counted": ["direct malloc/calloc/realloc/free", "C runtime internal allocations not routed through wrapped C++ operators", "allocator metadata, fragmentation, stacks and static storage"],
                "reported_bytes": "requested C++ allocation payload; wrapper header and runtime allocator overhead are excluded",
                "wrapper_overhead": "per-allocation aligned size header is added to the forwarded real operator-new request and reported separately; it is not included in payload metrics",
                "peak_definition": "peak_live_requested_bytes covers current-epoch allocations only; peak_total_live_bytes includes all intercepted requested payload live during the epoch, including pre-existing allocations",
                "live_accounting": "per-epoch allocation counters reset at begin(); process-wide live requested payload and peak-total-live counters continue across epochs and include buffers allocated before the epoch",
                "warmup": "each executable process runs a full request three times before stage profiling to initialize static regexes, tokenizer tables, workspaces and containers",
                "self_test": "known std::string, std::vector, new[] allocations and matching frees are checked before profiling",
            },
            "persistent_assets_source_bytes": {
                "bert_mini_vocab_inc": (CORE / "bert_mini_vocab.inc").stat().st_size,
                "unicode_tables_inc": (CORE / "unicode_tables.inc").stat().st_size,
            },
            "stack_usage_bytes": stack_report(compiler, build_dir),
            "repetitions": samples,
            "observed_ranges": variability(samples),
        }
        print(json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    main()
