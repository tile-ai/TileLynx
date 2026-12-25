"""Regression checks for the access validator's completion-barrier contract."""

import unittest

import tilelang  # noqa: F401 - register the bundled TVM before importing tvm
from tvm import tirx

from validate_source_access import verify_frontends


def end(point):
    return tirx.IfThenElse(
        tirx.const(True, "bool"),
        tirx.Evaluate(tirx.call_extern("int32", "printf", f"TLDBG3|{point}|E|test")),
        None,
    )


def barrier(scope="shared"):
    return tirx.Evaluate(tirx.call_intrin("int32", "tirx.tvm_storage_sync", scope))


def function(body):
    return tirx.PrimFunc([], body[0] if len(body) == 1 else tirx.SeqStmt(body))


def completion_body():
    return [
        stmt
        for point in ("copy_read", "copy_write", "shared_read")
        for stmt in (end(point), barrier())
    ]


class AccessValidationTests(unittest.TestCase):
    def setUp(self):
        self.baseline = function([tirx.Evaluate(0)])

    def test_expected_completion_barriers_pass(self):
        verify_frontends(self.baseline, function(completion_body()))
        # Frontend launch axes are For nodes too, but do not turn a uniform
        # kernel-root completion into a loop-local observation.
        tx = tirx.Var("tx", "int32")
        binding = tirx.IterVar(None, tx, tirx.IterVar.ThreadIndex, "threadIdx.x")
        launched = tirx.For(
            tx,
            0,
            32,
            tirx.ForKind.THREAD_BINDING,
            tirx.SeqStmt(completion_body()),
            thread_binding=binding,
        )
        verify_frontends(self.baseline, function([launched]))

    def test_missing_extra_wrong_scope_and_wrong_point_fail(self):
        for change in ("missing", "extra", "scope", "point", "before_end"):
            with self.subTest(change=change):
                body = completion_body()
                if change == "missing":
                    body.pop()
                if change == "extra":
                    body.append(barrier())
                if change == "scope":
                    body[-1] = barrier("warp")
                if change == "point":
                    body[-2] = end("while")
                if change == "before_end":
                    body[-2:] = body[-2:][::-1]
                with self.assertRaises(AssertionError):
                    verify_frontends(self.baseline, function(body))

    def test_barrier_inside_branch_or_loop_fails(self):
        for control in ("if", "for", "while"):
            with self.subTest(control=control):
                body = completion_body()
                inner = tirx.SeqStmt(body[-2:])
                if control == "if":
                    wrapped = tirx.IfThenElse(tirx.Var("condition", "bool"), inner, None)
                elif control == "for":
                    wrapped = tirx.For(tirx.Var("i", "int32"), 0, 2, tirx.ForKind.SERIAL, inner)
                else:
                    wrapped = tirx.While(tirx.Var("condition", "bool"), inner)
                with self.assertRaises(AssertionError):
                    verify_frontends(self.baseline, function(body[:-2] + [wrapped]))

    def test_additional_source_load_fails(self):
        body = completion_body()
        x = tirx.decl_buffer((1,), "float32", name="x")
        body.append(tirx.Evaluate(x[0]))
        with self.assertRaises(AssertionError):
            verify_frontends(self.baseline, function(body))


if __name__ == "__main__":
    unittest.main()
