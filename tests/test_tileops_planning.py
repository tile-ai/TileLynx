"""Planning must preserve actual source identity and reject incomplete discovery."""

from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent / "tileops"))
import definitions
import fixed_cases
import planning


class PlanningTests(unittest.TestCase):
    def test_same_name_in_different_macro_factory_scope(self):
        macro_type = type("Macro", (), {"__module__": "tilelang.language.eager.builder"})

        def external_factory(body):
            def main():
                body()

            return main

        def make_launch():
            def body():
                with T.Kernel(1):  # noqa: F821 - source-only DSL fixture
                    pass

            owner = body
            body = macro_type()
            body.orig_func = owner

            def local_main():
                body()

            return owner, body, local_main

        owner, body, local_main = make_launch()
        self.assertIs(definitions._kernel_owner(local_main), local_main)
        self.assertIs(definitions._kernel_owner(external_factory(body)), owner)

    def test_definition_tracks_body_identity_and_restores_decorator(self):
        class Body:
            def same_as(self, other):
                return self is other

        def original(function, **kwargs):
            return SimpleNamespace(body=Body())

        language = SimpleNamespace(prim_func=original)

        def kernel():
            pass

        root = Path(__file__).resolve().parent
        with self.assertRaisesRegex(RuntimeError, "exit"):
            with definitions.track(language, root) as locate:
                first = language.prim_func(kernel)
                second = language.prim_func()(kernel)
                self.assertEqual(locate(SimpleNamespace(body=first.body))["name"], "kernel")
                self.assertEqual(locate(second)["name"], "kernel")
                self.assertIsNone(locate(SimpleNamespace(body=Body())))
                raise RuntimeError("exit")
        self.assertIs(language.prim_func, original)

    def test_multisource_plan_uses_definition_not_factory_and_filters_samples(self):
        text = "@T.prim_func\ndef main(x, y):\n    with T.Kernel(1):\n        y[0] = x[0]\n"
        signature = [
            dict(name="x", parameter_name="x_handle", dtype="float32", tensor=True, rank=1)
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            compiles = []
            for i, name in enumerate(("one.py", "two.py")):
                (root / name).write_text(text, encoding="utf-8")
                compiles.append(
                    dict(
                        compile=i,
                        function="main",
                        inputs=signature,
                        source_candidates=[name],
                        build_locations=[dict(file="wrong.py", line=100)],
                        definition_location=dict(file=name, decorator_line=1, name="main"),
                    )
                )
            selected = dict(id="two", op="Two", workload="small", row_index=0, dtype_case={})
            execution = dict(compiles=compiles, launches=[dict(compile=0), dict(compile=1)])
            case = planning.build(root, selected, dict(inputs={}, row={}), execution)
            fixed_cases.validate_execution(execution, case)
            self.assertEqual(fixed_cases.sources(case), ["one.py", "two.py"])
            self.assertEqual(fixed_cases.expected_samples(case, "two.py"), {("program1_x", 1)})
            self.assertEqual(fixed_cases.monitor(root, case, "one.py")["points"][0]["line"], 4)
            with self.assertRaisesRegex(ValueError, "Select the source"):
                fixed_cases.monitor(root, case)
            compiles[0]["definition_location"] = None
            with self.assertRaisesRegex(ValueError, "exact PrimFunc"):
                planning.build(root, selected, dict(inputs={}, row={}), execution)

    def test_macro_alias_resolves_to_actual_launch_input(self):
        text = (
            "@T.macro\ndef body(value, result):\n    with T.Kernel(1):\n"
            "        result[0] = value[0]\n@T.prim_func\ndef main(x, y):\n    body(x, y)\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "macro.py").write_text(text, encoding="utf-8")
            compiled = dict(
                compile=0,
                function="main",
                source_candidates=["macro.py"],
                definition_location=dict(file="macro.py", decorator_line=5, name="main"),
                inputs=[
                    dict(name="x", parameter_name="x_handle", tensor=True, rank=1, dtype="float32")
                ],
            )
            case = planning.build(
                root,
                dict(id="macro", op="Macro", workload="small", row_index=0, dtype_case={}),
                dict(inputs={}, row={}),
                dict(compiles=[compiled], launches=[dict(compile=0)]),
            )
            self.assertEqual(case["programs"][0]["points"][0]["buffer"], "value[0]")
            self.assertEqual(case["bindings"]["program0_x"]["input_name"], "x")
            self.assertEqual(fixed_cases.monitor(root, case)["points"][0]["line"], 4)


if __name__ == "__main__":
    unittest.main()
