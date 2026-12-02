"""Smoke and accounting checks for the statically linked MinGW profile harness."""
import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

CORE = Path(__file__).resolve().parents[1]
SCRIPT = CORE / "tools/profile_memory.py"


class MemoryProfilerTests(unittest.TestCase):
    def test_linker_wrapped_measurements_are_consistent(self):
        if not shutil.which("g++") or not shutil.which("objdump"):
            self.skipTest("MinGW g++ and objdump are required for allocation profiling")
        result = subprocess.run([sys.executable, str(SCRIPT), "--repetitions", "1"],
                                check=True, capture_output=True, text=True)
        report = json.loads(result.stdout)
        self.assertIn("GCC-6.3.0", report["compiler"])
        self.assertEqual(report["instrumentation"]["self_test"],
                         "known std::string, std::vector, new[] allocations and matching frees are checked before profiling")
        self.assertIn("maximum_input_complete_pipeline", report["repetitions"][0])
        maximum_tokenizer = report["repetitions"][0]["maximum_input_tokenizer"]
        self.assertLess(maximum_tokenizer["largest_request_bytes"], 49152)
        cjk_tokenizer = report["repetitions"][0]["cjk_input_tokenizer"]
        self.assertLess(cjk_tokenizer["largest_request_bytes"], 21984)
        all_removed_tokenizer = report["repetitions"][0]["all_removed_tokenizer"]
        self.assertLess(all_removed_tokenizer["gross_allocated_bytes"], 58998)
        self.assertGreater(report["repetitions"][0]["fixed_sizes_bytes"]["request_context"], 46984)
        workspace_profiles = report["repetitions"][0]["workspace_profiles"]
        cold_max = workspace_profiles["cold_first_call"]["maximum_ascii"]
        cold_short = workspace_profiles["cold_first_call"]["short"]
        warm_short = workspace_profiles["warm_repeated"]["short"]
        self.assertGreater(cold_max["workspace_capacity"]["retained_bytes"], 0)
        self.assertGreaterEqual(cold_max["stats"]["peak_total_live_bytes"],
                                cold_max["stats"]["live_at_epoch_start_bytes"])
        self.assertLess(warm_short["stats"]["gross_allocated_bytes"],
                        cold_short["stats"]["gross_allocated_bytes"])
        self.assertGreater(warm_short["stats"]["live_at_epoch_start_bytes"],
                           cold_short["stats"]["live_at_epoch_start_bytes"])
        self.assertGreaterEqual(warm_short["stats"]["peak_total_live_delta_bytes"],
                                warm_short["stats"]["peak_live_requested_bytes"])
        self.assertIn("maximum_ascii", workspace_profiles["warm_repeated"])
        self.assertIn("cjk_heavy", workspace_profiles["warm_repeated"])
        self.assertIn("all_removed", workspace_profiles["warm_repeated"])
        warm_single_token = workspace_profiles["warm_repeated"]["maximum_single_token"]
        self.assertGreaterEqual(warm_single_token["stats"]["largest_request_bytes"], 4097)
        self.assertGreater(warm_single_token["workspace_capacity"]["encoded_token"], 4097)
        self.assertIn("same_size_20_calls", workspace_profiles)
        self.assertIn("alternating_20_calls", workspace_profiles)
        self.assertGreaterEqual(warm_short["stats"]["peak_total_live_bytes"],
                                warm_short["stats"]["live_at_epoch_start_bytes"])
        context_creation = report["repetitions"][0]["request_context_construction"]
        self.assertEqual(context_creation["after_release"]["live_at_snapshot_bytes"], 0)
        self.assertGreater(context_creation["live_at_creation"]["gross_allocated_bytes"], 46984)
        self.assertEqual(report["repetitions"][0]["warmed_stage_samples"]["tensor_preparation"]["allocations"], 0)
        self.assertEqual(report["repetitions"][0]["warmed_stage_samples"]["decoder"]["allocations"], 0)
        released = report["repetitions"][0]["independent_contexts"]["after_release"]
        self.assertEqual(released["live_at_snapshot_bytes"], 0)
        self.assertEqual(released["gross_allocated_bytes"], released["gross_freed_bytes"])


if __name__ == "__main__":
    unittest.main()
