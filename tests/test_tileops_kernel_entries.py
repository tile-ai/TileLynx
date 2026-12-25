"""Explicit kernel selection stays pinned and never weakens fixed acceptance."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent / "tileops"))
import kernel_entries
from inventory import sha
from manifest_workloads import constructor_tensors, generate_workload

HERE = Path(__file__).parent / "tileops"


class KernelEntryTests(unittest.TestCase):
    def test_fixture_device_scope_includes_constructor_and_restores_on_error(self):
        current = ["cuda"]
        seen = []
        api = SimpleNamespace(
            run_device=lambda: current[0], set_run_device=lambda d: current.__setitem__(0, d)
        )

        def build(call):
            seen.append(current[0])
            return SimpleNamespace(gen_inputs=lambda: (current[0],))

        factory = SimpleNamespace(workload=build, inputs=None)
        with patch.dict(sys.modules, {"workloads.device": api}):
            _, inputs = generate_workload(factory, None, "cpu")
            self.assertEqual(seen, ["cpu"])
            self.assertEqual(inputs, ("cpu",))
            self.assertEqual(current, ["cuda"])
            factory.workload = lambda c: (_ for _ in ()).throw(ValueError("construction failed"))
            with self.assertRaises(ValueError):
                generate_workload(factory, None, "cpu")
            self.assertEqual(current, ["cuda"])

    def test_constructor_state_uses_frozen_workload_values(self):
        tensor = object()
        call = SimpleNamespace(
            signature=SimpleNamespace(ctor_tensors={"scale": {}}), specs={"scale": object()}
        )
        self.assertIs(
            constructor_tensors(call, SimpleNamespace(tensors={"scale": tensor}))["scale"], tensor
        )
        with self.assertRaisesRegex(ValueError, "constructor tensor"):
            constructor_tensors(call, SimpleNamespace())
        call.specs["scale"] = None
        self.assertEqual(constructor_tensors(call, SimpleNamespace()), {"scale": None})

    def test_rebuilt_body_requires_exact_explicit_source_and_signature(self):
        source = "@T.prim_func\ndef main(x):\n    with T.Kernel(1):\n        y = x[0]\n"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "kernel.py"
            path.write_text(source)
            entry = dict(
                source="kernel.py",
                source_sha256=sha(path),
                function="main",
                function_line=2,
                compiled_function="main",
                bindings={"p": dict(parameter_name="x_handle", input_name="x", dtype="float32")},
            )
            compiled = dict(
                source_candidates=["kernel.py"],
                function="main",
                definition_location=None,
                inputs=[dict(name="x", parameter_name="x_handle", dtype="float32")],
            )
            with patch.object(kernel_entries, "entries", return_value=[entry]):
                found, location = kernel_entries.match(root, {"id": "case"}, compiled)
                self.assertEqual(location, dict(file="kernel.py", name="main", decorator_line=1))
                with self.assertRaisesRegex(ValueError, "absent"):
                    kernel_entries.match(root, {"id": "case"}, dict(compiled, function="other"))
                program, bindings = kernel_entries.program(found, [(0, compiled)])
                self.assertEqual(program["launches"], [0])
                compiled["inputs"][0]["dtype"] = "int32"
                with self.assertRaisesRegex(ValueError, "ABI"):
                    kernel_entries.program(found, [(0, compiled)])
                compiled["definition_location"] = dict(location, decorator_line=99)
                with self.assertRaisesRegex(ValueError, "conflicts"):
                    kernel_entries.match(root, {"id": "case"}, compiled)
                path.write_text(source + "# changed\n")
                with self.assertRaisesRegex(ValueError, "source changed"):
                    kernel_entries.match(root, {"id": "case"}, compiled)

    def test_catalog_enumerates_all_regions_and_output_only_binding(self):
        cases = json.loads((HERE / "cases/kernel-entries.json").read_text())["cases"]
        self.assertEqual(
            [p["compiled_function"] for p in cases["dsadensefwd"]], ["split_rows", "combine"]
        )
        for key in ("clampfwd", "maskedfillfwd"):
            self.assertEqual(cases[key][0]["points"][0]["when"], "after")
        for programs in cases.values():
            for program in programs:
                ids = {p["id"] for p in program["points"]}
                self.assertEqual(ids, set(program["bindings"]))
                self.assertEqual(ids, set(program["point_functions"]))
                self.assertEqual(len(program["source_sha256"]), 64)
        output = cases["sinusoidalfwd"][0]
        self.assertEqual(next(iter(output["bindings"].values()))["phase"], "after")
        self.assertEqual(output["points"][0]["collective"], {"ready": True})

    def test_missing_declared_kernel_cannot_silently_shrink_plan(self):
        import planning

        location = dict(file="kernel.py", decorator_line=1, name="main")
        execution = dict(
            compiles=[dict(compile=0, definition_location=None)], launches=[dict(compile=0)]
        )
        with (
            patch.object(kernel_entries, "entries", return_value=[{"one": 1}, {"two": 2}]),
            patch.object(kernel_entries, "match", return_value=({"one": 1}, location)),
        ):
            with self.assertRaisesRegex(ValueError, "every explicit kernel"):
                planning.build(Path("."), {"id": "case"}, {}, execution)


if __name__ == "__main__":
    unittest.main()
