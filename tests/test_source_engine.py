import importlib
import linecache
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from tilelynx.runtime.source_loader import source_loader
from tilelynx import cli


class SourceEngineTests(unittest.TestCase):
    def test_real_package_relative_import_and_restoration(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            package = root / "tldbg_test_package"
            package.mkdir()
            (package / "__init__.py").write_text("")
            (package / "sibling.py").write_text("VALUE = 7\n")
            chosen = package / "custom_name.py"
            chosen.write_text("raise RuntimeError('original must not run')\n")
            original = chosen.read_bytes()
            cache, meta = dict(linecache.cache), list(sys.meta_path)
            sys.path.insert(0, temp)
            try:
                with source_loader(
                    chosen, "from .sibling import VALUE\nRESULT = VALUE + 2\n"
                ) as state:
                    module = importlib.import_module("tldbg_test_package.custom_name")
                    self.assertEqual(module.RESULT, 9)
                    self.assertEqual(Path(module.__file__), chosen)
                    self.assertEqual(module.__package__, "tldbg_test_package")
                    self.assertEqual(state["loads"], 1)
                self.assertTrue(state["restored"])
                self.assertEqual(cache, linecache.cache)
                self.assertEqual(meta, sys.meta_path)
                self.assertEqual(original, chosen.read_bytes())
            finally:
                sys.path.remove(temp)
                for name in list(sys.modules):
                    if name.startswith("tldbg_test_package"):
                        del sys.modules[name]

    def test_hook_restoration_on_exception_and_missing_import(self):
        with tempfile.TemporaryDirectory() as temp:
            file = Path(temp) / "unused.py"
            file.write_text("x=1")
            with self.assertRaisesRegex(RuntimeError, "driver failed"):
                with source_loader(file, "x=2") as state:
                    raise RuntimeError("driver failed")
            self.assertTrue(state["restored"])
            self.assertEqual(state["loads"], 0)

    def test_cli_driver_arguments_after_separator(self):
        with (
            patch(
                "sys.argv",
                [
                    "tilelynx",
                    "run",
                    "driver.py",
                    "--monitor",
                    "m.json",
                    "--output",
                    "cap",
                    "--",
                    "--output",
                    "driver-output",
                ],
            ),
            patch(
                "tilelynx.runtime.unified_capture.run",
                return_value={"numerical_status": "not_checked"},
            ) as run,
        ):
            cli.main()
        self.assertEqual(run.call_args.kwargs["driver_args"], ["--output", "driver-output"])


if __name__ == "__main__":
    unittest.main()
