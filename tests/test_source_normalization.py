"""Parsed DSL normalization must not execute symbolic builder conditions in Python."""

import ast
import unittest
from tilelynx.source_analysis.normalize import normalized


SOURCE = """
def factory():
    def builder(condition):
        with T.If(condition):
            with T.Then():
                emit(1)
            with T.Else():
                emit(2)
    @T.macro
    def macro(condition):
        with T.If(condition):
            with T.Then():
                emit(3)
    @T.prim_func
    def main():
        def nested_builder(condition):
            with T.If(condition):
                with T.Then():
                    emit(4)
        with T.If(condition):
            with T.Then():
                builder(condition)
    return builder
"""


class NormalizationTests(unittest.TestCase):
    def test_ordinary_helpers_keep_builder_semantics_and_nested_scope_resets(self):
        before, after = ast.parse(SOURCE), normalized(SOURCE)

        def functions(tree):
            return {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}

        original, rewritten = functions(before), functions(after)
        for name in ("builder", "nested_builder"):
            self.assertEqual(ast.dump(original[name]), ast.dump(rewritten[name]))
        self.assertIsInstance(rewritten["macro"].body[0], ast.If)
        self.assertIsInstance(rewritten["main"].body[1], ast.If)

    def test_preserved_helper_never_requests_python_truth_of_symbolic_condition(self):
        class Condition:
            def __bool__(self):
                raise AssertionError("Python evaluated an IR condition")

        class Context:
            def __enter__(self):
                pass

            def __exit__(self, *args):
                pass

        class Language:
            If = Then = Else = staticmethod(lambda *args: Context())
            macro = prim_func = staticmethod(lambda f: f)

        namespace = dict(T=Language, emit=lambda value: None)
        exec(
            compile(ast.fix_missing_locations(normalized(SOURCE)), "<normalized>", "exec"),
            namespace,
        )
        namespace["factory"]()(Condition())


if __name__ == "__main__":
    unittest.main()
