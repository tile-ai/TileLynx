"""Source identity, offline evidence, and report isolation checks (no TVM)."""

import ast
import copy
import json
from pathlib import Path
import tempfile
import unittest

from tilelynx.source_analysis.operations import annotate, inventory
from tilelynx.compiler_analysis.provenance.evidence import files
from tilelynx.reporting.provenance import load

SOURCE = """import tilelang.language as T
def build():
    @T.prim_func
    def kernel(A, B, x):
        T.copy(A, x)
        T.copy(B, x)
        T.gemm(x, x, B)
    return kernel
"""


class ProvenanceTests(unittest.TestCase):
    def test_static_ids_distinguish_writes_and_include_source_revision(self):
        values = inventory(SOURCE)
        self.assertEqual([s["kind"] for s in values], ["copy", "copy", "gemm"])
        self.assertEqual(len({s["id"] for s in values}), 3)
        self.assertEqual(values, inventory(SOURCE))
        self.assertNotEqual(values[0]["id"], inventory(SOURCE + "\n")[0]["id"])
        self.assertEqual(values[0]["function"], "build.kernel")

    def test_calls_only_in_prim_func_and_no_evaluation_during_analysis(self):
        source = SOURCE + "\nT.copy(side_effect(), target)\n"
        tree, sources = annotate(ast.parse(source), source, "tag")
        self.assertEqual(len(sources), 3)
        self.assertIn("T.copy(side_effect(), target)", ast.unparse(tree))
        self.assertIn("tag(T.copy(A, x)", ast.unparse(tree))

    def manifest(self):
        source = inventory(SOURCE)[0]
        return dict(
            schema="tilelang-provenance-v1",
            status="captured",
            sources=[source],
            files=[
                "tile-0.py",
                "tile-0.json",
                "expanded-0.py",
                "expanded-0.json",
                "device.py",
                "device.json",
            ],
            operations=[dict(id="op000000", source_id=source["id"], ir="copy")],
            checkpoints=[
                dict(
                    stage="tile",
                    file="tile-0.py",
                    operations=[dict(source_id=source["id"], ir="copy")],
                ),
                dict(
                    stage="expanded",
                    file="expanded-0.py",
                    regions=[dict(id="op000000", ir="store")],
                ),
            ],
            variables=[],
            point_links={"p": dict(source_ids=[source["id"]], when="before")},
            device=dict(carriers=[], observations=[], related=[]),
        )

    def test_offline_paths_and_identity_references_are_checked(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "provenance").mkdir()
            path = root / "provenance/manifest.json"
            m = self.manifest()
            path.write_text(json.dumps(m))
            self.assertEqual(len(files(root, m["sources"])), 7)
            for mutation in ("path", "owner", "source", "stage"):
                bad = copy.deepcopy(m)
                if mutation == "path":
                    bad["files"][0] = "../../secret.py"
                if mutation == "owner":
                    bad["variables"] = [dict(owner="op999")]
                if mutation == "source":
                    bad["operations"][0]["source_id"] = "missing"
                if mutation == "stage":
                    bad["checkpoints"] = bad["checkpoints"][:1]
                path.write_text(json.dumps(bad))
                with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                    files(root, m["sources"])

    def test_report_keeps_unmapped_device_and_does_not_invent_before_producer(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "provenance").mkdir()
            m = self.manifest()
            (root / "provenance/manifest.json").write_text(json.dumps(m))
            for name in m["files"]:
                (root / "provenance" / name).write_text("snapshot")
            result = load(root, enabled=True)
            stages = result["operations"][0]["stages"]
            self.assertEqual(stages["tile"]["status"], "linked")
            self.assertEqual(stages["expanded"]["status"], "linked")
            self.assertEqual(stages["device"]["status"], "unmapped")
            self.assertEqual(result["observations"], [])
            self.assertEqual(load(root, enabled=False)["status"], "not_collected")


if __name__ == "__main__":
    unittest.main()
