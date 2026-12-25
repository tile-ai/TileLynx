"""Import and schema boundaries for the public runtime."""

import subprocess
import sys
import unittest


class ComponentTests(unittest.TestCase):
    def test_offline_protocols_do_not_load_emitters_or_gpu_runtime(self):
        script = """
import sys
from tilelynx.protocols.unified import value, parse
assert value(9007199254740993, 'int64') == 9007199254740993
assert not any(n == 'tilelang' or n.startswith('tilelang.') or
               n == 'tvm' or n.startswith('tvm.') or n == 'torch' or
               n.startswith('tilelynx.emitters') or
               n.startswith('tilelynx.runtime') for n in sys.modules)
"""
        subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True)

    def test_only_schema_three_monitors_are_accepted(self):
        from tilelynx.source_analysis.control_flow import prepare
        from tilelynx.instrument import Unsupported

        for schema in (1, 2, None, True, 3.0, "3"):
            with self.subTest(schema=schema), self.assertRaisesRegex(Unsupported, "schema 3"):
                prepare("", dict(schema=schema, source="kernel.py", points=[]))

    def test_saved_capture_requires_unified_schema(self):
        import json
        import tempfile
        from pathlib import Path
        from tilelynx.runtime.unified_evidence import verify

        with tempfile.TemporaryDirectory() as d:
            for schema in (1, "source-capture-v1", "source-samples-v2"):
                (Path(d) / "run.json").write_text(json.dumps({"schema": schema}))
                with self.subTest(schema=schema), self.assertRaisesRegex(ValueError, "schema 3"):
                    verify(Path(d))


if __name__ == "__main__":
    unittest.main()
