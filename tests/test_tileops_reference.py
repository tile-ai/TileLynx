"""Reference adapters preserve oracle semantics, including gradients and probes."""

import dataclasses
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent / "tileops"))
from upstream_reference import Invocation


@dataclasses.dataclass
class Comparison:
    checked_outputs: int = 1
    total_outputs: int = 1
    unchecked_reason: object = None


class ReferenceTests(unittest.TestCase):
    def test_absent_optional_inputs_are_aligned_by_the_declared_signature(self):
        from manifest_workloads import align_inputs

        call = SimpleNamespace(
            signature=SimpleNamespace(inputs=["a", "bias", "b"]),
            specs=dict(a=object(), bias=None, b=object()),
        )
        self.assertEqual(align_inputs(call, [1, 2]), dict(a=1, bias=None, b=2))
        self.assertEqual(align_inputs(call, [1, None, 2]), dict(a=1, bias=None, b=2))
        with self.assertRaisesRegex(ValueError, "input count"):
            align_inputs(call, [1])

    def test_gpu_fixture_preparation_finishes_in_a_separate_process(self):
        import json
        import tempfile
        import fixtures

        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)

            def child(argv, output, label, env, timeout, cwd):
                request = json.loads(Path(argv[-1]).read_text())
                self.assertEqual(request["generation_device"], "cuda")
                (output / "case.json").write_text(json.dumps(dict(inputs={}, input_device="cuda")))

            with (
                patch.object(fixtures, "run", side_effect=child) as run,
                patch.object(fixtures, "materialize") as materialize,
            ):
                result = fixtures.prepare(
                    folder, folder, "Op", "small", {}, 1, generation_device="cuda"
                )
            materialize.assert_not_called()
            run.assert_called_once()
            self.assertEqual(result["input_device"], "cuda")

    def test_backward_reference_builds_graph_and_negative_control_must_fail(self):
        import torch

        def reference(x):
            x = x.detach().requires_grad_()
            return torch.autograd.grad(x.square().sum(), x)[0]

        def compare(actual, expected, evidence):
            torch.testing.assert_close(actual, expected)
            return Comparison()

        control = SimpleNamespace(name="wrong-gradient", run=lambda ref, values: ref(*values) + 1)
        invocation = Invocation.__new__(Invocation)
        invocation.workload = SimpleNamespace(ref_program=reference)
        invocation.reference_inputs = (torch.tensor([1.0]),)
        invocation.evidence = SimpleNamespace(kind="exact", controls=[control])
        module = SimpleNamespace(compare_outputs=compare, describe=lambda x: None)
        with patch.dict(sys.modules, {"workloads.numerics": module}), torch.no_grad():
            result = invocation.check(torch.tensor([2.0]))
        self.assertTrue(result["passed"], result)
        self.assertEqual(result["negative_controls"], ["wrong-gradient"])

    def test_probe_runs_inside_invocation_and_cannot_be_silently_omitted(self):
        import torch

        calls = []

        def run(x):
            calls.append(x.clone())
            return x * 2

        def probe(operation, values):
            self.assertEqual(operation(values[0]).item(), 6)

        invocation = Invocation.__new__(Invocation)
        invocation.inputs = (torch.tensor(3),)
        invocation.implementation = SimpleNamespace(reset=None, args=None, run=run)
        invocation.evidence = SimpleNamespace(probe=probe)
        invocation.probe_passed = None
        self.assertEqual(invocation.run().item(), 6)
        self.assertEqual(len(calls), 2)
        self.assertTrue(invocation.probe_passed)


if __name__ == "__main__":
    unittest.main()
