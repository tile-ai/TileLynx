"""CPU checks for source identity and truthful acceptance, no TileLang needed."""

from pathlib import Path
import sys
import tempfile
import types
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples/tileops"))
from common import cases, load_upstream, locate


class IntegrationTests(unittest.TestCase):
    def test_branch_and_line_identity_survives_blank_lines(self):
        source = "def factory():\n    if op == 'softmax':\n        T.reduce_sum(x, y)\n    else:\n        T.reduce_sum(x, y)\n"
        point = dict(
            id="sum", factory="factory", branch="op == 'softmax'", statement="T.reduce_sum(x, y)"
        )
        self.assertEqual(locate(source, point)["line"], 3)
        self.assertEqual(locate("\n\n" + source, point)["line"], 5)
        with self.assertRaisesRegex(ValueError, "uniquely"):
            locate(source, {k: v for k, v in point.items() if k != "branch"})

    def test_renamed_factory_and_buffer_work_without_hashes(self):
        point = dict(id="p", factory="renamed", statement="T.copy(new_name, output)")
        self.assertEqual(locate("def renamed():\n    T.copy(new_name, output)\n", point)["line"], 2)
        with self.assertRaises(ValueError):
            locate("def renamed():\n    T.copy(wrong, output)\n", point)

    def test_loop_metadata_preserves_source_not_lowered_order(self):
        source = "def f():\n    for k in T.Serial(3):\n        for i, j in T.Parallel(4, 8):\n            x[i, j] = y[k, i, j]\n"
        p = locate(source, dict(id="x", factory="f", statement="x[i,j] = y[k,i,j]"))
        self.assertEqual([x["line"] for x in p["enclosing_loops"]], [2, 3])

    def test_wrong_installed_package_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "src/tileops").mkdir(parents=True)
            (root / "src/tileops/__init__.py").touch()
            original = sys.modules.get("tileops")
            fake = types.ModuleType("tileops")
            fake.__file__ = str(root / "wrong/tileops/__init__.py")
            sys.modules["tileops"] = fake
            try:
                with self.assertRaisesRegex(ValueError, "already imported"):
                    load_upstream(root, "tileops")
            finally:
                if original is None:
                    del sys.modules["tileops"]
                else:
                    sys.modules["tileops"] = original

    def test_matrix_has_all_three_dtypes_and_paths(self):
        matrix = cases()
        self.assertEqual(len(matrix), 21)
        self.assertEqual(len({c["id"] for c in matrix}), 21)
        self.assertEqual({c["dtype"] for c in matrix}, {"float16", "bfloat16", "float32"})


if __name__ == "__main__":
    unittest.main()
