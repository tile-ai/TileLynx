"""Capture metadata for delegated kernels and frontend-bound launch grids."""

import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from tilelynx.runtime import builds, parameters


class FrontendFactoryTests(unittest.TestCase):
    def test_launch_uses_position_for_shared_buffer_names(self):
        from tilelynx.runtime.unified_capture import _launch_arguments

        names = ["src", "src", "pages", "pages", "Slots"]
        values = tuple(range(5))
        self.assertEqual(_launch_arguments(names, values, {}), values)
        self.assertEqual(_launch_arguments(names, values[:4], {"Slots": 4}), values)
        self.assertEqual(_launch_arguments(["a", "b"], (), {"b": 1, "a": 0}), (0, 1))
        for args, kwargs in [
            (values[:4], {}),
            (values, {"extra": 1}),
            (values[:4], {"src": 0}),
            (values[:4], {"missing": 0}),
        ]:
            with self.assertRaises(TypeError):
                _launch_arguments(names, args, kwargs)

    def test_grid_expands_local_bindings_by_identity(self):
        class Var:
            dtype = "int32"
            name = "blocks"

        class IntImm(int):
            pass

        class Add:
            dtype = "int32"

            def __init__(self, a, b):
                self.a, self.b = a, b

        class Bind:
            def __init__(self, var, value):
                self.var, self.value = var, value

        def visit(body, callback):
            for node in body:
                callback(node)

        arg, step, blocks = Var(), Var(), Var()
        body = [Bind(step, Add(arg, IntImm(1))), Bind(blocks, Add(step, IntImm(2)))]
        point = dict(_frontend_grid=[blocks, arg, 1])
        tirx = SimpleNamespace(Bind=Bind, stmt_functor=SimpleNamespace(post_order_visit=visit))
        with patch.dict(sys.modules, {"tvm": SimpleNamespace(tirx=tirx)}):
            builds._resolve_grid([point], SimpleNamespace(body=body))
        self.assertNotIn("_frontend_grid", point)
        for n in (1, 17):
            self.assertEqual(
                [parameters.evaluate(x, {"blocks": n}) for x in point["grid"]], [n + 3, n, 1]
            )

    def test_macro_factory_only_intercepts_the_selected_closure_and_restores(self):
        class Result:
            def with_attr(self, name, value):
                setattr(self, name, value)
                return self

        def original(function, **kwargs):
            return Result()

        tilelang = ModuleType("tilelang")
        language = tilelang.language = ModuleType("tilelang.language")
        language.prim_func = original

        def factory(body):
            @language.prim_func(private=True)
            def main():
                body()

            return main

        modules = {"tilelang": tilelang, "tilelang.language": language}
        with patch.dict(sys.modules, modules):
            with self.assertRaisesRegex(RuntimeError, "exit"):
                with builds.session([dict(id="p")], False) as session:
                    body = builds.macro_body(lambda f: f, ["p"])(lambda: None)
                    self.assertFalse(hasattr(factory(lambda: None), "tldbg_build_id"))
                    self.assertEqual(factory(body).tldbg_build_id, 0)
                    self.assertEqual(session["builds"], {0: [dict(id="p")]})
                    raise RuntimeError("exit")
            self.assertIs(language.prim_func, original)


if __name__ == "__main__":
    unittest.main()
