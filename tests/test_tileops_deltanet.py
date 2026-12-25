"""Saved-state oracles must remain independent and detect wrong intermediates."""

from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent / "tileops"))
import torch
from scenarios.deltanet import reference, compare, supplement, NAMES


class DeltaNetTests(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(42)
        self.inputs = tuple(
            (torch.randn(1, 2, 8, 4, generator=g) * 0.1).bfloat16() for _ in range(3)
        )
        self.inputs += ((torch.rand(1, 2, 8, generator=g) * 0.5).bfloat16(),)
        self.refs = reference(*self.inputs, 4)
        self.actual = [torch.zeros_like(self.inputs[2])] + [
            self.refs[n].to(torch.float32 if n == "S" else torch.bfloat16) for n in NAMES
        ]

    def test_state_matches_independent_token_recurrence(self):
        _, k, v, beta = [x.double() for x in self.inputs]
        h = torch.zeros(1, 2, 4, 4, dtype=torch.float64)
        for t in range(8):
            residual = beta[:, :, t, None] * (v[:, :, t] - (k[:, :, t, None, :] @ h).squeeze(-2))
            h = h + k[:, :, t, :, None] * residual[:, :, None, :]
            if (t + 1) % 4 == 0:
                torch.testing.assert_close(
                    self.refs["S"][:, :, (t + 1) // 4], h, atol=1e-12, rtol=1e-12
                )
        compare(self.actual, self.refs, torch.bfloat16)

    def test_chunk_one_and_zero_beta_closed_forms(self):
        q, k, v, beta = self.inputs
        r = reference(q, k, v, beta, 1)
        torch.testing.assert_close(r["w"], k.double() * beta.double().unsqueeze(-1))
        torch.testing.assert_close(r["u"], v.double() * beta.double().unsqueeze(-1))
        r = reference(q, k, v, torch.zeros_like(beta), 4)
        for n in ("S", "w", "u"):
            self.assertEqual(int(r[n].count_nonzero()), 0)
        self.assertTrue(
            torch.equal(r["Aw"].reshape(1, 2, 2, 4, 4), torch.eye(4).double().expand(1, 2, 2, 4, 4))
        )

    def test_every_returned_intermediate_is_required(self):
        upstream = dict(
            passed=None,
            status="reference_incomplete",
            evidence_kind="partial",
            checked_outputs_passed=True,
            comparison=dict(checked_outputs=1, total_outputs=6, max_abs_err=0),
        )
        result = supplement(upstream, self.actual, self.inputs, 4)
        self.assertTrue(result["passed"])
        self.assertEqual(result["comparison"]["checked_outputs"], 6)
        self.assertEqual(len(result["negative_controls"]), 5)
        for i, name in enumerate(NAMES, 1):
            bad = list(self.actual)
            bad[i] = torch.zeros_like(bad[i])
            with self.assertRaises(ValueError, msg=name):
                compare(bad, self.refs, torch.bfloat16)
        for change in (dict(checked_outputs_passed=False), dict(status="reference_failed")):
            with self.assertRaises(ValueError):
                supplement(dict(upstream, **change), self.actual, self.inputs, 4)

    def test_shape_dtype_nonfinite_and_semantic_corruptions(self):
        variants = []
        for i in range(1, 6):
            for value in (
                self.actual[i].flatten(),
                self.actual[i].double(),
                self.actual[i] * float("nan"),
            ):
                bad = list(self.actual)
                bad[i] = value
                variants.append(bad)
        bad = list(self.actual)
        bad[1] = bad[1].roll(1, dims=2)
        variants.append(bad)
        bad = list(self.actual)
        bad[4], bad[5] = bad[5], bad[4]
        variants.append(bad)
        bad = list(self.actual)
        bad[2] = bad[2].flip(-1)
        variants.append(bad)
        bad = list(self.actual)
        bad[5] = bad[5].clone()
        bad[5].flatten()[0] += self.refs["u"].abs().max().item() * 0.1
        variants.append(bad)
        bad = list(self.actual)
        bad[2] = torch.eye(4).bfloat16().expand(1, 2, 2, 4, 4).reshape_as(bad[2]).clone()
        bad[3] = bad[2].clone()
        variants.append(bad)
        for actual in variants:
            with self.assertRaises(ValueError):
                compare(actual, self.refs, torch.bfloat16)
        bad_ref = dict(self.refs, S=self.refs["S"] * float("nan"))
        with self.assertRaisesRegex(ValueError, "non-finite reference"):
            compare(self.actual, bad_ref, torch.bfloat16)

    def test_supplement_failure_cannot_leave_a_passed_reference(self):
        from upstream_reference import Invocation

        invocation = Invocation.__new__(Invocation)
        invocation.name = "DeltaNetChunkFwdOp"
        invocation.chunk_size = 4
        invocation.reference_inputs = self.inputs
        invocation.workload = SimpleNamespace(ref_program=lambda *args: self.actual[0])
        invocation.evidence = SimpleNamespace(kind="partial", controls=[])
        from test_tileops_reference import Comparison

        module = SimpleNamespace(
            compare_outputs=lambda *args: Comparison(1, 6, "intermediates unchecked"),
            describe=lambda _: "partial",
        )
        actual = list(self.actual)
        actual[4] = torch.zeros_like(actual[4])
        with patch.dict(sys.modules, {"workloads.numerics": module}):
            result = invocation.check(actual)
        self.assertIs(result["passed"], False)
        self.assertEqual(result["status"], "reference_failed")

    def test_complete_upstream_reference_takes_precedence(self):
        from upstream_reference import Invocation
        from test_tileops_reference import Comparison

        invocation = Invocation.__new__(Invocation)
        invocation.name = "DeltaNetChunkFwdOp"
        invocation.reference_inputs = self.inputs
        invocation.workload = SimpleNamespace(ref_program=lambda *args: self.actual)
        invocation.evidence = SimpleNamespace(kind="exact", controls=[])
        module = SimpleNamespace(
            compare_outputs=lambda *args: Comparison(6, 6), describe=lambda _: None
        )
        with (
            patch.dict(sys.modules, {"workloads.numerics": module}),
            patch("scenarios.deltanet.supplement") as missing,
        ):
            result = invocation.check(self.actual)
        missing.assert_not_called()
        self.assertTrue(result["passed"])


if __name__ == "__main__":
    unittest.main()
