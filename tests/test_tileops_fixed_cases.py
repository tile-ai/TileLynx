"""Fixed Op acceptance must not inherit file-level passes or guess source locations."""

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent / "tileops"))
import fixed_cases
import release
from inventory import sha

HERE = Path(__file__).parent / "tileops"


class FixedOpTests(unittest.TestCase):
    def test_release_requires_actual_revisions(self):
        catalog = json.loads((HERE / "cases/repository.json").read_text())
        suite = fixed_cases.load(HERE / "cases/repository-observations.json")
        revisions = dict(source_commit="a" * 40, validation_commit="b" * 40)
        for key in revisions:
            for replacement in ("0" * 40, "c" * 40):
                record = dict(revisions, schema=3)
                record[key] = replacement
                with (
                    self.subTest(key=key, replacement=replacement),
                    self.assertRaisesRegex(ValueError, key),
                ):
                    release.verify_results(record, catalog, suite, revisions)

    def test_release_batches_partition_all_cases_and_match_result_rows(self):
        def batch(name, *ids):
            return dict(
                batch=name,
                cases=list(ids),
                gpu="H200",
                results_sha256="a" * 64,
                log_sha256="b" * 64,
            )

        rows = [dict(case_id="a", batch="one"), dict(case_id="b", batch="two")]
        one, two = batch("one", "a"), batch("two", "b")

        def check(batches):
            release.verify_batches(dict(results=rows, batches=batches), {"a", "b"})

        check([two, one])
        for invalid in (
            [],
            [one],
            [one, two, batch("extra")],
            [one, batch("one", "b")],
            [one, batch("two", "a", "b")],
            [one, batch("two", "b", "unknown")],
            [batch("one", "b"), batch("two", "a")],
            [one, dict(two, log_sha256="0" * 64)],
            [one, dict(two, results_sha256="")],
        ):
            with self.subTest(batches=invalid), self.assertRaises(ValueError):
                check(invalid)

    def test_acceptance_detects_changed_observations_even_with_equal_counts(self):
        suite = fixed_cases.load(HERE / "cases/repository-observations.json")
        catalog = json.loads((HERE / "cases/repository.json").read_text())
        plans = fixed_cases.frozen_plans(catalog, suite)
        suite["cases"].reverse()
        reordered = fixed_cases.frozen_plans(catalog, suite)
        self.assertEqual(fixed_cases.plan_digest(plans), fixed_cases.plan_digest(reordered))
        case = plans["abs-fp16"]
        for key, value in (("buffer", "x[1]"), ("thread", 1), ("block", [1, 0, 0]), ("line", 161)):
            changed = copy.deepcopy(case)
            changed["programs"][0]["points"][0][key] = value
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, "Plan drift.*" + key):
                fixed_cases.check_plan(changed, case, case["id"])
        with self.assertRaisesRegex(ValueError, "launches"):
            fixed_cases.check_plan({"launches": [1, 0]}, {"launches": [0, 1]})
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            fixed_cases.frozen_plans(catalog, dict(suite, cases=suite["cases"] * 2))

    def test_shared_source_does_not_pass_an_unrun_op(self):
        cases = [
            dict(id="abs", op="Abs", source="shared.py"),
            dict(id="add", op="Add", source="shared.py"),
        ]
        result = fixed_cases.summarize(
            cases, [dict(fixed_case_id="abs", op="Abs", status="passed")], 205
        )
        self.assertEqual(result["passed_ops"], 1)
        self.assertEqual(result["selected_ops"], 2)
        self.assertEqual(result["ops"][1]["status"], "incomplete")

    def test_all_required_cases_must_pass(self):
        cases = [dict(id="small", op="Op"), dict(id="large", op="Op")]
        results = [
            dict(fixed_case_id="small", op="Op", status="passed"),
            dict(fixed_case_id="large", op="Op", status="baseline_only_file_previously_checked"),
        ]
        self.assertEqual(fixed_cases.summarize(cases, results, 205)["passed_ops"], 0)
        results[1]["status"] = "passed"
        self.assertEqual(fixed_cases.summarize(cases, results, 205)["passed_ops"], 1)
        results[1]["status"] = "comparison_review_required"
        summary = fixed_cases.summarize(cases, results, 205)
        self.assertEqual(summary["passed_ops"], 0)
        self.assertEqual(summary["ops"][0]["status"], "comparison_review_required")

    def test_misattribution_and_duplicate_results_are_rejected(self):
        case = dict(id="one", op="Op")
        result = dict(fixed_case_id="one", op="Op", status="passed")
        for results in (
            [result, result],
            [dict(result, op="Other")],
            [dict(result, fixed_case_id="unknown")],
        ):
            with self.assertRaises(ValueError):
                fixed_cases.summarize([case], results, 205)
        with self.assertRaises(ValueError):
            fixed_cases.summarize([], [], 205)

    def test_fixed_anchor_ignores_factory_delegation_but_rejects_changed_source(self):
        source = (
            "def factory():\n    return helper()\n"
            "def helper():\n    @T.prim_func\n    def main(x, y):\n"
            "        with T.Kernel(1):\n            y[0] = x[0]\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "kernel.py"
            path.write_text(source, encoding="utf-8")
            case = dict(
                source="kernel.py",
                source_sha256=sha(path),
                programs=[
                    dict(
                        function="main",
                        function_line=5,
                        points=[dict(id="x", line=7)],
                        anchors={"7": "y[0] = x[0]"},
                    )
                ],
            )
            self.assertEqual(fixed_cases.monitor(root, case)["points"][0]["line"], 7)
            wrong = copy.deepcopy(case)
            wrong["programs"][0]["points"][0]["line"] = 2
            with self.assertRaisesRegex(ValueError, "outside"):
                fixed_cases.monitor(root, wrong)
            path.write_text(source.replace("y[0] = x[0]", "y[0] = -x[0]"), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "identity changed"):
                fixed_cases.monitor(root, case)

    def test_dispatch_and_signature_must_match_without_using_factory_location(self):
        program = dict(function="main", launches=[0], expected_inputs=[dict(name="x", rank=1)])
        case = dict(source="shared.py", expected_launches=1, programs=[program])
        compiled = dict(
            compile=0,
            source_candidates=["shared.py"],
            function="main",
            inputs=program["expected_inputs"],
            build_locations=[dict(line=999)],
        )
        execution = dict(compiles=[compiled], launches=[dict(compile=0)])
        fixed_cases.validate_execution(execution, case)
        compiled["inputs"] = [dict(name="x", rank=2)]
        with self.assertRaisesRegex(ValueError, "signature"):
            fixed_cases.validate_execution(execution, case)
        execution["launches"] = []
        with self.assertRaisesRegex(ValueError, "launch count"):
            fixed_cases.validate_execution(execution, case)

    def test_checked_in_suite_has_distinct_ops_and_complete_oracle_bindings(self):
        suite = fixed_cases.default_suite()
        self.assertEqual(len({c["op"] for c in suite["cases"]}), 12)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            bad = copy.deepcopy(suite)
            bad["cases"][0]["bindings"] = {}
            path.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "binding"):
                fixed_cases.load(path)

    @staticmethod
    def two_launch_case():
        # Current Argmax has a single launch. Keep a two-program fixture to
        # exercise missing, reordered and duplicated launches independently.
        return dict(
            id="split",
            source="split.py",
            expected_launches=2,
            check="input_bits",
            bindings={"launch0_x": {}, "launch1_partial_keys": {}},
            programs=[
                dict(
                    function="main",
                    launches=[i],
                    expected_inputs=[dict(name=arg)],
                    points=[dict(id=f"launch{i}_{arg}")],
                )
                for i, arg in enumerate(["x", "partial_keys"])
            ],
        )

    def test_multiple_launches_bind_observations_to_their_actual_program(self):
        case = self.two_launch_case()
        suite = dict(schema=2, cases=[case])
        self.assertEqual(
            fixed_cases.expected_samples(case), {("launch0_x", 0), ("launch1_partial_keys", 1)}
        )
        execution = dict(
            compiles=[
                dict(
                    compile=i,
                    function=p["function"],
                    source_candidates=[case["source"]],
                    inputs=p["expected_inputs"],
                )
                for i, p in enumerate(case["programs"])
            ],
            launches=[dict(compile=0), dict(compile=1)],
        )
        fixed_cases.validate_execution(execution, case)
        execution["launches"].reverse()
        with self.assertRaisesRegex(ValueError, "signature"):
            fixed_cases.validate_execution(execution, case)
        with tempfile.TemporaryDirectory() as directory:
            case["programs"][1]["launches"] = [0]
            path = Path(directory) / "bad.json"
            path.write_text(json.dumps(suite), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "exactly one"):
                fixed_cases.load(path)

    def test_missing_or_wrong_launch_samples_do_not_pass(self):
        from unittest.mock import patch
        import fixed_checks

        case = self.two_launch_case()
        good = dict(
            samples=[
                dict(point="launch0_x", launch=0),
                dict(point="launch1_partial_keys", launch=1),
            ]
        )
        with patch.object(fixed_checks, "check_capture", return_value=good):
            fixed_checks.check(Path("unused"), case, {}, {}, 1)
        for samples in [
            good["samples"][:1],
            good["samples"] * 2,
            [dict(point="launch0_x", launch=1), dict(point="launch1_partial_keys", launch=0)],
        ]:
            with patch.object(fixed_checks, "check_capture", return_value=dict(samples=samples)):
                with self.assertRaisesRegex(ValueError, "expected launches"):
                    fixed_checks.check(Path("unused"), case, {}, {}, 1)

    def test_fixed_output_oracles_reject_wrong_values_and_dtype(self):
        import torch
        from scenarios import representative

        cases = [
            (dict(op="AbsFwdOp"), {"input": torch.tensor([-2.0, 1.0])}, torch.tensor([2.0, 1.0])),
            (
                dict(op="AddFwdOp"),
                {
                    "input": torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
                    "other": torch.tensor([[2.0, 3.0]]),
                },
                torch.tensor([[3.0, 5.0], [5.0, 7.0]]),
            ),
            (
                dict(op="SoftmaxFwdOp", row={"dim": -1}),
                {"x": torch.tensor([[0.0, 0.0]])},
                torch.tensor([[0.5, 0.5]]),
            ),
        ]
        for spec, inputs, output in cases:
            with self.subTest(op=spec["op"]):
                self.assertTrue(representative.check(spec, inputs, output)["passed"])
                self.assertFalse(representative.check(spec, inputs, output + 0.1)["passed"])
                self.assertFalse(representative.check(spec, inputs, output.double())["passed"])
                bad = output.clone()
                bad.flatten()[0] = float("nan")
                self.assertFalse(representative.check(spec, inputs, bad)["passed"])

    def test_expanded_output_oracles_and_integer_indices(self):
        import torch
        from scenarios import representative

        values = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        image = values.reshape(1, 1, 2, 2)
        cases = [
            ("GELUFwdOp", {}, {"input": torch.zeros(1)}, torch.zeros(1)),
            ("SumFwdOp", {"dim": -1}, {"input": values}, torch.tensor([3.0, 7.0])),
            (
                "ArgmaxFwdOp",
                {"dim": -1},
                {"input": torch.tensor([[2.0, 2.0, 1.0]])},
                torch.tensor([0]),
            ),
            ("CumsumFwdOp", {"dim": -1}, {"input": values}, torch.tensor([[1.0, 3.0], [3.0, 7.0]])),
            (
                "LayerNormFwdOp",
                {"normalized_shape": [2], "eps": 0.0},
                {
                    "input": torch.tensor([[1.0, 3.0]]),
                    "weight": torch.tensor([2.0, 3.0]),
                    "bias": torch.tensor([1.0, -1.0]),
                },
                torch.tensor([[-1.0, 2.0]]),
            ),
            ("AvgPool2dFwdOp", {"kernel_size": 2}, {"input": image}, torch.tensor([[[[2.5]]]])),
            (
                "AdaptiveMaxPool2dFwdOp",
                {"output_size": [1, 1]},
                {"input": image},
                torch.tensor([[[[4.0]]]]),
            ),
            (
                "GEMMFwdOp",
                {"trans_a": True, "trans_b": True},
                {"a": torch.tensor([[1.0], [2.0]]), "b": torch.tensor([[3.0, 4.0], [5.0, 6.0]])},
                torch.tensor([[11.0, 17.0]]),
            ),
        ]
        for op, row, inputs, output in cases:
            with self.subTest(op=op):
                spec = dict(op=op, row=row)
                self.assertTrue(representative.check(spec, inputs, output)["passed"])
                self.assertFalse(representative.check(spec, inputs, output + 1)["passed"])


if __name__ == "__main__":
    unittest.main()
