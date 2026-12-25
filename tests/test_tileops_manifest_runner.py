"""Manifest test plumbing must retain execution identity and fail closed."""

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
import json
import types
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent / "tileops"))
import discovery
import inventory
import observations
import scan
import checks
import scan_report
import manifest_workloads as workloads
import references
import serialization
import processes
from scenarios import rms_norm

HERE = Path(__file__).parent / "tileops"

SPEC = importlib.util.spec_from_file_location("tileops_file_coverage", HERE / "coverage.py")
coverage = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(coverage)


class ManifestRunnerTests(unittest.TestCase):
    def test_reference_exit_code_can_proceed_to_independent_capture_checks(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            process = types.SimpleNamespace(wait=lambda timeout: 2)
            with patch.object(processes.subprocess, "Popen", return_value=process):
                with self.assertRaisesRegex(RuntimeError, "exit 2"):
                    processes.run(["capture"], root, "strict", {}, 1, root)
                processes.run(["capture"], root, "reference", {}, 1, root, accepted=(0, 2))

    def test_specializations_share_one_rank_compatible_observation(self):
        import copy

        source = (
            "def build():\n    @T.prim_func\n    def main(x, weight, y):\n"
            "        with T.Kernel(4) as b:\n            y[b] = 0\n"
        )
        compiled = dict(
            function="main",
            build_locations=[dict(line=1)],
            inputs=[
                dict(name="x", parameter_name="x_handle", tensor=True, dtype="float32", rank=2),
                dict(
                    name="weight",
                    parameter_name="weight_handle",
                    tensor=True,
                    dtype="float32",
                    rank=1,
                ),
            ],
        )
        other = copy.deepcopy(compiled)
        other["inputs"][0]["rank"] = 3
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "kernel.py"
            path.write_text(source)
            cfg, binding = observations.points(path, [compiled, other])
            self.assertEqual(len(cfg["points"]), 1)
            self.assertEqual(cfg["points"][0]["buffer"], "weight[0]")
            self.assertEqual(binding["input_0"]["parameter_name"], "weight_handle")
            other["inputs"][1]["rank"] = 2
            with self.assertRaisesRegex(ValueError, "stable rank"):
                observations.points(path, [compiled, other])

    def test_nonfinite_manifest_bounds_roundtrip_as_standard_json(self):
        import math

        source = dict(bounds=[-float("inf"), 0.0, float("inf")], nested=dict(value=float("nan")))
        encoded = json.dumps(serialization.encode(source), allow_nan=False)
        restored = serialization.decode(json.loads(encoded))
        self.assertEqual(restored["bounds"], source["bounds"])
        self.assertTrue(math.isnan(restored["nested"]["value"]))
        self.assertEqual(serialization.encode(restored), serialization.encode(source))
        with self.assertRaisesRegex(ValueError, "reserved"):
            serialization.encode({serialization.TAG: "a user value"})
        with self.assertRaisesRegex(ValueError, "Invalid"):
            serialization.decode({serialization.TAG: "unknown"})

    def test_launched_function_name_selects_factory_variant(self):
        source = (
            "def build():\n"
            "    @T.prim_func\n"
            "    def biased(x, y):\n"
            "        with T.Kernel(4) as b:\n"
            "            y[b] = x[b] + 1\n"
            "    @T.prim_func\n"
            "    def plain(x, y):\n"
            "        with T.Kernel(4) as b:\n"
            "            y[b] = x[b]\n"
        )
        compiled = dict(
            function="plain",
            build_locations=[dict(line=1)],
            inputs=[
                dict(name="x", parameter_name="x_handle", tensor=True, dtype="float32", rank=1)
            ],
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "kernel.py"
            path.write_text(source)
            cfg, _ = observations.points(path, [compiled])
            self.assertEqual(cfg["points"][0]["line"], 9)
            compiled["function"] = "unknown"
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                observations.points(path, [compiled])

    def test_gla_requires_both_prefix_and_every_saved_state(self):
        import torch
        from scenarios.gla import supplement

        upstream = dict(
            status="reference_incomplete",
            evidence_kind="partial",
            checked_outputs_passed=True,
            device="cpu",
            comparison=dict(checked_outputs=2, total_outputs=3, max_abs_err=0.0),
        )
        states = torch.ones(1, 3, 1, 2, 2)
        expected = (None, None, states)
        result = supplement(upstream, expected, expected)
        self.assertEqual(result["comparison"]["checked_outputs"], 3)
        wrong = states.clone()
        wrong[:, 1] = 0
        with self.assertRaises(AssertionError):
            supplement(upstream, (None, None, wrong), expected)
        with self.assertRaises(ValueError):
            supplement(upstream, expected, expected[:2])
        with self.assertRaises(ValueError):
            supplement(dict(upstream, checked_outputs_passed=False), expected, expected)

    def test_sequence_inputs_preserve_structure_and_independent_reference_storage(self):
        import torch
        from upstream_reference import clone

        values = ([torch.arange(2), torch.arange(3)], None, {"dim": 0})
        frozen = clone(values)
        values[0][0].zero_()
        self.assertIsInstance(frozen, tuple)
        self.assertIsInstance(frozen[0], list)
        self.assertEqual(frozen[0][0].tolist(), [0, 1])
        self.assertEqual(frozen[1:], (None, {"dim": 0}))

    def test_duplicate_workload_labels_are_selected_by_row_identity(self):
        entry = dict(
            status="implemented",
            workloads=[
                dict(label="same", dtype_cases=[{"T": "float16"}], N=4),
                dict(label="same", dtype_cases=[{"T": "float16"}], N=8),
            ],
        )
        api = types.ModuleType("tileops.manifest")
        api.load_manifest = lambda: {"Op": entry}
        api.load_adts = lambda: {}
        api.entry_plan = lambda *args: None
        api.instantiate = lambda plan, row, dtype: row["N"]
        with patch.dict(sys.modules, {"tileops.manifest": api}):
            self.assertEqual(workloads.resolve("Op", "same", {"T": "float16"}, 1)[0], 8)
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                workloads.resolve("Op", "same", {"T": "float16"})

    def test_reference_return_mismatch_requires_adapter_not_a_false_bug(self):
        import torch

        signature = types.SimpleNamespace(
            inputs=["input"],
            outputs=["output", "indices"],
            forward_arguments=lambda tensors: (list(tensors), {}),
        )
        tensor = types.SimpleNamespace(shape=(1, 1, 2, 2), dtype="float32")
        call = types.SimpleNamespace(
            signature=signature,
            arguments=lambda: {"output_size": (2, 2)},
            specs=dict(output=tensor, indices=tensor),
        )
        spec = dict(
            op="PoolIndices",
            entry=dict(
                ref_api="torch.nn.functional.adaptive_max_pool2d", signature=dict(inputs={})
            ),
        )
        result = references.check(
            spec,
            call,
            {"input": torch.ones(1, 1, 4, 4)},
            [torch.ones(1, 1, 2, 2), torch.zeros(1, 1, 2, 2)],
        )
        self.assertIsNone(result["passed"])
        self.assertIn("return contract", result["reason"])

    def test_entry_bits_are_verified_against_snapshot_not_the_printed_value(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "instrumented").mkdir()
            before = root / "instrumented/launches/0"
            before.mkdir(parents=True)
            (root / "run.json").write_text(
                json.dumps(
                    dict(
                        status="passed",
                        numerical_status="failed",
                        inputs_equal=False,
                        outputs_bitwise_equal=False,
                        cross_run=dict(status="different", insertion_effect="unresolved"),
                    )
                )
            )
            execution = dict(
                launches=[dict(compile=0)],
                compiles=[dict(outputs=[], parameters=[dict(name="x_handle")])],
            )
            (root / "instrumented/execution.json").write_text(json.dumps(execution))
            (before / "before.json").write_text(
                json.dumps([dict(dtype="uint32", file="before-0.bin")])
            )
            (before / "before-0.bin").write_bytes((41).to_bytes(4, "little"))
            baseline = root / "baseline/launches/0"
            baseline.mkdir(parents=True)
            (baseline / "before.json").write_text(
                json.dumps([dict(dtype="uint32", file="before-0.bin")])
            )
            (baseline / "before-0.bin").write_bytes((42).to_bytes(4, "little"))
            row = dict(point="p", launch=0, dtype="uint32", index=0, bits=41)
            bindings = dict(p=dict(name="x", parameter_name="x_handle"))
            with patch("tilelynx.runtime.unified_evidence.verify"):
                (root / "records.jsonl").write_text(json.dumps(row) + "\n")
                self.assertTrue(checks.check_capture(root, bindings)["passed"])
                row["bits"] = 42
                (root / "records.jsonl").write_text(json.dumps(row) + "\n")
                with self.assertRaisesRegex(ValueError, "Printed bits"):
                    checks.check_capture(root, bindings)

    def test_scan_report_escapes_errors_and_uses_the_measured_denominator(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            result = dict(
                op="Example",
                case_id="small",
                status="baseline_failed",
                error="<script>bad()</script>",
            )
            summary = scan.aggregate([dict(path="a"), dict(path="b")], [result])
            summary.update(
                revision="abc",
                workload_mode="smoke",
                complete=True,
                manifest_ops=1,
                manifest_calls=2,
            )
            (root / "summary.json").write_text(json.dumps(summary))
            (root / "results.json").write_text(json.dumps([result]))
            scan_report.write(root)
            text = (root / "report.html").read_text()
            self.assertIn("&lt;script&gt;bad()", text)
            self.assertNotIn("<script>bad()", text)
            self.assertIn("0/2 (0.00%)", (root / "coverage.svg").read_text())

    def test_generic_observation_is_at_entry_and_does_not_add_a_collective(self):
        source = "def build():\n    @T.prim_func\n    def main(x, y):\n        with T.Kernel(4) as b:\n            y[b] = x[b]\n"
        compiled = dict(
            inputs=[
                dict(name="x", parameter_name="x_handle", tensor=True, dtype="float32", rank=1)
            ],
            build_locations=[dict(line=1)],
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "kernel.py"
            path.write_text(source)
            cfg, binding = observations.points(path, [compiled, compiled])
        self.assertEqual(len(cfg["points"]), 1)
        self.assertEqual(cfg["points"][0]["line"], 5)
        self.assertEqual(cfg["points"][0]["buffer"], "x[0]")
        self.assertNotIn("collective", cfg["points"][0])
        self.assertEqual(binding["input_0"]["parameter_name"], "x_handle")

    def test_mixed_results_do_not_become_green_file_coverage(self):
        files = [dict(path="a"), dict(path="b")]
        results = [
            dict(op="one", case_id="1", status="passed", files=[dict(path="a", status="passed")]),
            dict(op="two", case_id="2", status="failed", files=[dict(path="a", status="failed")]),
        ]
        summary = scan.aggregate(files, results)
        self.assertEqual(summary["covered_files"], 0)
        self.assertEqual(summary["files"][0]["status"], "mixed")
        self.assertEqual(summary["files"][1]["status"], "not_tested")

    def test_compiled_but_not_launched_file_is_not_executed(self):
        data = dict(
            compiles=[dict(source_candidates=["a"]), dict(source_candidates=["b"])],
            launches=[dict(compile=1)],
        )
        self.assertEqual(discovery.executed_files(data), ["b"])
        data["launches"] = []
        with self.assertRaisesRegex(ValueError, "executed"):
            discovery.executed_files(data)

    def test_ambiguous_sources_are_not_guessed(self):
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            discovery.executed_files(
                dict(compiles=[dict(source_candidates=["a", "b"])], launches=[dict(compile=0)])
            )

    def test_inventory_counts_files_not_functions_or_helpers(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "a.py").write_text(
                "@T.prim_func\ndef one(): pass\n@T.prim_func\ndef two(): pass\n"
            )
            (root / "b.py").write_text("def helper(): pass\n")
            with patch.object(inventory, "git", return_value="a.py\nb.py"):
                rows = inventory.inventory(root)
            self.assertEqual(len(rows), 1)
            self.assertEqual(len(rows[0]["definitions"]), 2)

    def test_failure_or_discovery_alone_never_counts_as_passed_coverage(self):
        files = [dict(path="a"), dict(path="b")]
        result = coverage.summarize(files, ["a"], [], True)
        self.assertEqual(result["covered_files"], 0)
        self.assertEqual(result["files"][0]["status"], "executed_not_checked")
        self.assertEqual(coverage.summarize(files, ["a"], ["a"], False)["covered_files"], 0)
        self.assertEqual(coverage.summarize(files, ["a"], ["a"], True)["percent"], 50)
        with self.assertRaises(ValueError):
            coverage.summarize(files, [], ["a"], True)

    def test_anchor_is_source_relative_and_rejects_ambiguity(self):
        source = "def _held_row():\n    part[0] = T.rsqrt(x[0])\n"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "kernel.py"
            path.write_text(source)
            self.assertEqual(rms_norm.monitor(path)["points"][0]["line"], 2)
            path.write_text("\n\n" + source)
            self.assertEqual(rms_norm.monitor(path)["points"][0]["line"], 4)
            path.write_text(source + "    part[0] = T.rsqrt(x[1])\n")
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                rms_norm.monitor(path)

    def test_independent_oracle_and_wrong_output(self):
        import torch

        x, weight = torch.ones((1, 4)), torch.full((4,), 2.0)
        rrms, result = rms_norm.expected(x, weight, 0.0)
        self.assertTrue(torch.equal(rrms, torch.ones_like(rrms)))
        self.assertTrue(rms_norm.check_output(result, x, weight, 0.0)["passed"])
        self.assertFalse(rms_norm.check_output(result + 0.5, x, weight, 0.0)["passed"])
        spec = rms_norm.reference([x, weight], [dict(id="rrms")], 0.0)
        self.assertEqual(spec["points"]["rrms"]["samples"][0]["value"], 1.0)


if __name__ == "__main__":
    unittest.main()
