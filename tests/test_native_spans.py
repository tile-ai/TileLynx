"""Native source mapping and report evidence checks without importing TVM."""

import ast
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tilelynx.source_analysis.operations import annotate
from tilelynx.source_analysis.span_map import build, resolve
from tilelynx.compiler_analysis import observation
from tilelynx.compiler_analysis.provenance.frontend import source_operation
from tilelynx.compiler_analysis.provenance.evidence import files
from tilelynx.reporting.provenance import load


SOURCE = """import tilelang.language as T
@T.prim_func
def main(A, B, C):
    T.copy(A, C); T.copy(B, C)
"""


class NativeSpanTests(unittest.TestCase):
    def mapping(self):
        tree, sources = annotate(ast.parse(SOURCE), SOURCE, "anchor")
        staged = (
            "from tilelynx.compiler_analysis.provenance.frontend "
            "import source_operation as anchor\n" + ast.unparse(tree)
        )
        return build(staged, "/work/kernel.py", sources), sources

    def test_rewritten_lines_disambiguate_same_original_line(self):
        mapping, sources = self.mapping()
        self.assertEqual(sources[0]["line"], sources[1]["line"])
        self.assertNotEqual(mapping["anchors"][0]["line"], mapping["anchors"][1]["line"])
        for anchor in mapping["anchors"]:
            span = dict(file=mapping["file"], line=anchor["line"], end_line=anchor["end_line"])
            self.assertEqual(resolve(mapping, span), [anchor["source_id"]])
            self.assertEqual(resolve(mapping, dict(span, file="/library/macro.py")), [])
        span = dict(file=mapping["file"], line=1, end_line=100)
        self.assertEqual(len(resolve(mapping, span)), 2)
        self.assertEqual(resolve(mapping, dict(span, line=100)), [])

    def test_only_imported_helper_and_known_ids_are_anchors(self):
        self.assertEqual(build("other(T.copy(A, B), 'fake')", "/work/kernel.py", [])["anchors"], [])

    def test_native_frontend_preserves_object_and_legacy_fallback(self):
        value = object()
        with patch.object(observation, "native_provenance", return_value=True):
            self.assertIs(source_operation(value, "id"), value)
        with (
            patch.object(observation, "native_provenance", return_value=False),
            patch(
                "tilelynx.compiler_analysis.provenance.frontend.operation", return_value="tagged"
            ) as legacy,
        ):
            self.assertEqual(source_operation(value, "id"), "tagged")
            legacy.assert_called_once_with(value, "id")

    def test_observer_registration_restored_after_failure(self):
        one, two = lambda *_: None, lambda *_: None
        with observation.subscribe(one):
            with self.assertRaisesRegex(RuntimeError, "sentinel"):
                with observation.subscribe(two):
                    self.assertEqual(observation._observers.get(), (one, two))
                    raise RuntimeError("sentinel")
            self.assertEqual(observation._observers.get(), (one,))
        self.assertEqual(observation._observers.get(), ())

    def manifest(self):
        mapping, sources = self.mapping()
        a = mapping["anchors"][0]
        fragment = dict(
            source_id=a["source_id"],
            ir="C[0] = A[0]",
            basis="native_source_span",
            span=dict(
                file=mapping["file"],
                line=a["line"],
                end_line=a["line"],
                column=1,
                end_column=1048576,
            ),
        )
        return dict(
            schema="tilelang-provenance-v1",
            status="captured",
            backend="native_span",
            sources=sources,
            source_map=mapping,
            operations=[],
            variables=[],
            point_links={},
            files=[
                "tile-0.py",
                "tile-0.json",
                "expanded-0.py",
                "expanded-0.json",
                "device.py",
                "device.json",
            ],
            checkpoints=[
                dict(
                    stage=s,
                    file=f"{s}-0.py",
                    operations=[],
                    regions=[],
                    native_fragments=[fragment],
                )
                for s in ("tile", "expanded")
            ],
            device=dict(carriers=[], observations=[], related=[], native_fragments=[fragment]),
        )

    def test_native_report_and_evidence_reject_false_source(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "provenance").mkdir()
            manifest = self.manifest()
            path = root / "provenance/manifest.json"
            path.write_text(json.dumps(manifest))
            for name in manifest["files"]:
                (root / "provenance" / name).write_text("C[0] = A[0]\n")
            self.assertEqual(len(files(root, manifest["sources"])), 7)
            report = load(root, enabled=True)
            first, second = report["operations"]
            for stage in ("tile", "expanded", "device"):
                self.assertEqual(
                    first["stages"][stage]["views"][0]["highlights"], [dict(line=1, kind="linked")]
                )
                self.assertEqual(second["stages"][stage]["status"], "unmapped")
            for mutation in ("id", "file", "ambiguous", "basis"):
                bad = copy.deepcopy(manifest)
                f = bad["device"]["native_fragments"][0]
                if mutation == "id":
                    f["source_id"] = manifest["sources"][1]["id"]
                if mutation == "file":
                    f["span"]["file"] = "/library/macro.py"
                if mutation == "ambiguous":
                    f["span"]["end_line"] = 100
                if mutation == "basis":
                    f["basis"] = "nearest_line"
                path.write_text(json.dumps(bad))
                with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                    files(root, manifest["sources"])


if __name__ == "__main__":
    unittest.main()
