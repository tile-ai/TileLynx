"""Targeted replay planning, protocol validation and offline comparison."""

import ast
import copy
import json
from pathlib import Path
import tempfile
import unittest

from tilelynx.attribution.plan import prepare_plan, pure_output, stage
from tilelynx.attribution.protocol import decode
from tilelynx.attribution.run import derive, _query
from tilelynx.instrument import Unsupported
from tilelynx.instrumentation.unified import inject
from tilelynx.source_analysis.control_flow import prepare


SOURCE = """import tilelang.language as T
@T.prim_func
def main(A: T.Tensor((8,), "int32"), C: T.Tensor((8,), "int32")):
    with T.Kernel(8, threads=32) as bx:
        T.copy(A[bx], C[bx])
"""


def plan_for(source=SOURCE):
    return prepare_plan(source, "kernel.py", {4}, 1, [5], 2)


class TargetedTests(unittest.TestCase):
    def setUp(self):
        self.plan = plan_for()
        self.point = self.plan["points"][0]["id"]
        self.target = dict(shape=[8], stride=[1], dtype="int32", parameter=1)
        self.ev = dict(
            control=[17, 1, 0],
            domain=dict(grid=[8, 1, 1], threads=[32, 1, 1]),
            sites={
                self.point: dict(shape=[8], stride=[1], offset=0, extent=[1], representative=True)
            },
            before=[],
            sample="01000000",
            records=[[1, 0, 5, 0, 0, 0, 0, 0, 0, 5, 1], [0] * 11],
        )

    def decode(self):
        return decode(self.plan, self.target, 17, self.ev)

    def test_private_sibling_keeps_public_signature(self):
        monitor = dict(
            schema=3,
            source="kernel.py",
            points=[
                dict(
                    id="x",
                    line=5,
                    when="before",
                    buffer="A[0]",
                    block=[0, 0, 0],
                    thread=0,
                    loops=[],
                )
            ],
        )
        text = stage(SOURCE, inject(SOURCE, prepare(SOURCE, monitor), enabled=False), self.plan)
        public, private = [n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef)]
        self.assertEqual([len(f.args.args) for f in (public, private)], [2, 4])
        self.assertNotIn("_observe", ast.unparse(public))
        self.assertNotIn("_finish", ast.unparse(private))
        self.assertIn("_target_observe", ast.unparse(private))
        self.assertEqual(text.count("T.copy(A[bx], C[bx])"), 2)
        self.assertTrue(pure_output(SOURCE, self.plan))

    def test_unselected_outputs_must_also_be_write_only(self):
        source = SOURCE.replace("def main(", 'def main(S: T.Tensor((8,), "int32"), ')
        for use, safe in [
            ("T.copy(A[bx], S[bx])", True),
            ("T.copy(src=A[bx], dst=S[bx])", True),
            ("T.copy(S[bx], A[bx])", False),
            ("if S[0] > 0:\n            A[bx] = 1", False),
            ("if bx == 0:\n            T.copy(A[bx], S[bx])", False),
            ("T.copy(S[bx], S[bx])", False),
        ]:
            with self.subTest(use=use):
                code = source + "        " + use + "\n"
                plan = prepare_plan(code, "kernel.py", {4}, 2, [5], 2)
                self.assertTrue(pure_output(code, plan, 2))
                self.assertEqual(pure_output(code, plan, 0), safe)

    def test_reject_hidden_and_unbounded_writes(self):
        for extra in [
            "T.copy(**kwargs)",
            "alias = C",
            "alias = C[0].buffer",
            "while bx > 1:\n            C[bx] = 2",
            "for i in T.serial(n):\n            C[i] = i",
        ]:
            with self.subTest(extra=extra), self.assertRaises(Unsupported):
                plan_for(SOURCE + "        " + extra + "\n")

    def test_zero_requires_marker_and_binding(self):
        self.ev["control"][1] = 0
        self.ev["records"][0] = [0] * 11
        self.assertEqual(self.decode()["status"], "no_observed_writer")
        for key, value in [("control", [0, 0, 0]), ("sites", {})]:
            original = self.ev[key]
            self.ev[key] = value
            with self.assertRaises(ValueError):
                self.decode()
            self.ev[key] = original
        self.ev["sites"][self.point]["stride"] = [2]
        with self.assertRaises(ValueError):
            self.decode()

    def test_alias_chain_cannot_hide_writes(self):
        for stmt in ("T.copy(A, alias)", "T.atomic_add(alias, 1)", "T.copy(src=A, dst=again)"):
            code = SOURCE + "        alias = C[bx]\n        again = alias\n        " + stmt + "\n"
            with (
                self.subTest(stmt=stmt),
                self.assertRaisesRegex(Unsupported, "indirect write destination"),
            ):
                plan_for(code)

    def test_atomic_extent_reaches_both_paths(self):
        for op in ("atomic_add", "atomic_min", "atomic_max"):
            code = SOURCE.replace("T.copy(A[bx], C[bx])", f"T.{op}(C[bx], A)")
            plan = plan_for(code)
            full = inject(code, plan["points"])
            private = stage(code, inject(code, plan["points"], enabled=False), plan)
            self.assertIn("_observe_access(C[bx], A, True", full)
            self.assertIn(", C[bx], A, True)", private)
            site = self.ev["sites"][self.point]
            site.update(representative=False, extent=[4])
            with self.assertRaisesRegex(ValueError, "non-scalar extent"):
                decode(plan, self.target, 17, self.ev)

    def test_slot_corruption(self):
        self.assertEqual(self.decode()["ctas"], [[5, 0, 0]])
        for field, value in enumerate([0, 2, 8, 1, 1, 2, 1, 1, 1, 4, 0]):
            with self.subTest(field=field), self.assertRaises(ValueError):
                altered = copy.deepcopy(self.ev)
                altered["records"][0][field] = value
                decode(self.plan, self.target, 17, altered)
        self.ev["records"][1] = self.ev["records"][0]
        with self.assertRaisesRegex(ValueError, "dirty"):
            self.decode()
        self.ev["control"][1] = 2
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.decode()

    def test_truncation_and_reproduction_are_independent(self):
        self.plan["capacity"] = 1
        self.ev["records"].pop()
        self.ev["control"] = [17, 2, 1]
        ctx = dict(
            plan=self.plan,
            target=self.target,
            original="01000000",
            reference=dict(shape=[1], dtype="int32", values=[0]),
            expected=dict(before=[], domain=self.ev["domain"], compile=dict(outputs=[])),
        )
        entry = dict(result=dict(atol=0, rtol=0, run_id="r"))
        for bits, expected in [
            ("01000000", "exact"),
            ("02000000", "variant"),
            ("00000000", "not_reproduced"),
        ]:
            self.ev["sample"] = bits
            result = derive(entry, ctx, 17, self.ev)
            self.assertEqual(result["reproduction"], expected)
            self.assertEqual(result["writes"]["status"], "truncated")
        self.ev["before"] = ["wrong"]
        with self.assertRaises(ValueError):
            derive(entry, ctx, 17, self.ev)

    def test_query_beyond_preview(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "errors.jsonl").write_text(
                "".join(json.dumps(dict(coordinates=[n])) + "\n" for n in range(105))
            )
            self.assertEqual(_query(dict(path=path), [104])["coordinates"], [104])
            with self.assertRaises(ValueError):
                _query(dict(path=path), [105])

    def test_validate_loop_coordinates(self):
        code = (
            SOURCE.split("        T.copy")[0]
            + """        for k in T.serial(1, 7, 2):
            for i in T.Parallel(4):
                C[bx] = A[i]
"""
        )
        plan = plan_for(code)
        (p,) = plan["points"]
        self.assertEqual(p["arrivals"], 12)
        self.ev["sites"] = {
            p["id"]: dict(shape=[8], stride=[1], offset=0, extent=[1], representative=False)
        }
        row, unused = self.ev["records"]
        row.extend([3, 1, 2, 0])
        unused.extend([0] * 4)
        self.assertEqual(
            decode(plan, self.target, 17, self.ev)["candidates"][0]["coordinates"], [3, 1]
        )
        for i, bad in enumerate([2, 4, 3, 1]):
            altered = copy.deepcopy(self.ev)
            altered["records"][0][11 + i] = bad
            with self.assertRaises(ValueError):
                decode(plan, self.target, 17, altered)

    def test_counter_upper_bound(self):
        self.plan["points"][0]["arrivals"] = 2**60
        with self.assertRaisesRegex(ValueError, "overflow"):
            self.decode()
