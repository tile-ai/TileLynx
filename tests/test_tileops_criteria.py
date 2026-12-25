"""Output semantics do not relax capture checks or hide partial references."""

import copy
from pathlib import Path
import sys
import unittest
import tempfile
import json
from contextlib import ExitStack
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent / "tileops"))
from criteria import classify, reference_status
from fixed_cases import summarize


class CriteriaTests(unittest.TestCase):
    def test_complete_oracle_can_include_validated_non_tensor_outputs(self):
        oracle = dict(
            passed=True,
            evidence_kind="custom",
            status="passed",
            comparison=dict(checked_outputs=1, total_outputs=2, unchecked_reason=None),
        )
        self.assertEqual(reference_status(oracle), "complete")
        self.assertEqual(reference_status(dict(oracle, evidence_kind="exact")), "complete")
        self.assertEqual(reference_status(dict(oracle, evidence_kind="partial")), "failed")
        for change in (
            dict(checked_outputs=0),
            dict(checked_outputs=3),
            dict(unchecked_reason="missing output oracle"),
        ):
            bad = copy.deepcopy(oracle)
            bad["comparison"].update(change)
            self.assertEqual(reference_status(bad), "failed")
        self.assertEqual(reference_status(dict(oracle, passed=False)), "failed")

    def test_worker_rejects_a_late_acceptance_error(self):
        import worker
        import fixed_checks
        import fixed_cases

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            execution = dict(
                launches=[dict(compile=0)],
                compiles=[dict(compile=0, source_candidates=["kernel.py"])],
            )
            for name, value in {
                "discovery/execution.json": execution,
                "discovery/reference.json": dict(passed=True),
                "discovery/environment.json": {},
                "file-0/capture/instrumented/execution.json": execution,
                "file-0/capture/instrumented/reference.json": dict(passed=True),
                "file-0/capture/baseline/reference.json": dict(passed=True),
            }.items():
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(json.dumps(value))
            # The worker creates its file directory; prepare capture files when
            # its first subprocess would normally run.
            capture = root / "file-0"
            capture.rename(root / "prepared")

            def run(*args, **kwargs):
                if args[2] == "capture":
                    (root / "prepared/capture").rename(root / "file-0/capture")

            job = dict(
                output=str(root),
                tileops=str(root),
                revision="rev",
                op="Op",
                case_id="one",
                fixed_case=dict(id="one", workload_row={}, input_specs={}),
                workload="tiny",
                dtype_case={},
                seed=0,
                max_bytes=16,
                timeout=1,
                inventory=[],
            )
            (root / "job.json").write_text(json.dumps(job))
            with ExitStack() as stack:
                patches = [
                    patch.object(sys, "argv", ["worker", str(root / "job.json")]),
                    patch.object(worker, "attach", return_value=root),
                    patch.object(
                        worker,
                        "git",
                        side_effect=lambda _, *a: "rev" if a[0] == "rev-parse" else "",
                    ),
                    patch.object(
                        worker, "prepare", return_value=dict(row={}, inputs={}, input_sha256="hash")
                    ),
                    patch.object(worker, "sha", return_value="hash"),
                    patch.object(worker, "executed_files", return_value=["kernel.py"]),
                    patch.object(worker, "run", side_effect=run),
                    patch.object(fixed_cases, "sources", return_value=["kernel.py"]),
                    patch.object(fixed_cases, "monitor", return_value={}),
                    patch.object(fixed_cases, "validate_execution"),
                    patch.object(fixed_checks, "check", return_value=dict(passed=True)),
                ]
                for context in patches:
                    stack.enter_context(context)
                self.assertEqual(worker.main(), 2)
            result = json.loads((root / "result.json").read_text())
            self.assertEqual(result["status"], "capture_failed")
            self.assertEqual(result["files"][0]["status"], "failed")
            self.assertIn("cross-run diagnostic", result["files"][0]["error"])

    def check(self, status="identical"):
        return dict(
            passed=True,
            cross_run=dict(
                status=status,
                insertion_effect="unresolved"
                if status == "different"
                else "no_difference_observed",
            ),
        )

    def refs(self):
        return {
            mode: dict(
                passed=True,
                comparison=dict(checked_outputs=2, total_outputs=2, unchecked_reason=None),
            )
            for mode in ("baseline", "instrumented")
        }

    def test_variation_keeps_causal_uncertainty_and_reference_requirement(self):
        status, evidence = classify(self.check("different"), self.refs())
        self.assertEqual(status, "passed_with_variation")
        self.assertEqual(evidence["insertion_effect"], "unresolved")
        refs = self.refs()
        refs["instrumented"]["passed"] = False
        with self.assertRaises(ValueError):
            classify(self.check("different"), refs)
        with self.assertRaises(ValueError):
            classify(dict(self.check(), passed=False), self.refs())

    def test_partial_prefix_is_recorded_and_excluded_from_full_acceptance(self):
        partial = dict(
            passed=None,
            status="reference_incomplete",
            checked_outputs_passed=True,
            comparison=dict(
                checked_outputs=1, total_outputs=6, unchecked_reason="Saved states unchecked"
            ),
        )
        refs = dict(baseline=partial, instrumented=partial)
        status, evidence = classify(self.check(), refs)
        self.assertEqual(status, "reference_partial")
        self.assertEqual(evidence["reference_coverage"]["instrumented"], "partial")
        cases = [dict(id="a", op="A"), dict(id="b", op="B")]
        results = [
            dict(fixed_case_id="a", op="A", status="passed_with_variation"),
            dict(fixed_case_id="b", op="B", status=status),
        ]
        summary = summarize(cases, results, 205)
        self.assertEqual(summary["passed_ops"], 1)
        self.assertEqual(summary["passed_with_variation_ops"], 1)
        self.assertEqual(summary["partial_reference_ops"], 1)
        for alteration in (dict(checked_outputs_passed=False), dict(status="reference_failed")):
            self.assertEqual(reference_status(dict(partial, **alteration)), "failed")
        bad = copy.deepcopy(partial)
        bad["comparison"]["checked_outputs"] = 0
        self.assertEqual(reference_status(bad), "failed")

    def test_forged_complete_reference_and_absent_diagnostics_fail(self):
        refs = self.refs()
        refs["instrumented"]["comparison"]["checked_outputs"] = 1
        with self.assertRaises(ValueError):
            classify(self.check(), refs)
        with self.assertRaises(ValueError):
            classify(dict(passed=True), self.refs())
        with self.assertRaises(ValueError):
            classify(self.check(), {"baseline": self.refs()["baseline"]})


if __name__ == "__main__":
    unittest.main()
