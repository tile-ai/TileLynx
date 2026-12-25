import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tilelynx.analysis import manifest
from tilelynx.reporting.locations import load, project
from tilelynx.reporting.render import generate


class LocationReportTests(unittest.TestCase):
    def fixture(self, folder, count=1):
        target = dict(
            id="parameter:1",
            output_id=None,
            parameter=1,
            name="C",
            snapshot=1,
            launch=0,
            compile=0,
            shape=[count],
            dtype="float32",
            stride=[1],
            storage_offset=0,
            alias_group=1,
        )
        point = dict(id="wb", line=4, source_path="kernel.py", writeback=dict(kernel="main"))
        data = dict(
            capture=folder / "capture",
            capture_hashes={"run.json": "digest"},
            run=dict(run_id="r", status="passed", writebacks=[{}]),
            contracts=[dict(launch=0, compile=0, points=[point])],
        )
        candidate = dict(
            point="wb",
            line=4,
            source="kernel.py",
            block=[0, 0, 0],
            thread=0,
            visit=0,
            coordinates=[],
            ordinals=[],
            origin=[0],
            extent=[count],
            writer_kind="store",
        )
        errors = [
            dict(
                index=i,
                coordinates=[i],
                actual="NaN",
                actual_bits="0x7fc00000",
                expected=None,
                abs_error=None,
                relative_error=None,
                reason="nan",
                attribution=dict(
                    status="unique_cta",
                    coverage="complete",
                    reasons=[],
                    writer_kind="unique_cta",
                    ctas=[[0, 0, 0]],
                    candidates=[candidate],
                ),
            )
            for i in range(count)
        ]
        summary = dict(
            schema="output-location-v1",
            status="completed",
            run_id="r",
            target=target,
            capture_integrity="passed",
            snapshot_complete=True,
            reference_sha256=None,
            elements=count,
            anomalies=count,
            preview=errors[:100],
            cta_attribution="analyzed",
        )
        folder.mkdir(exist_ok=True)
        (folder / "location.json").write_text(json.dumps(summary))
        (folder / "evidence.json").write_text(json.dumps(data["capture_hashes"]))
        (folder / "errors.jsonl").write_text(
            "".join(
                json.dumps(
                    dict(e, run_id="r", launch=0, compile=0, target=target["id"], parameter=1)
                )
                + "\n"
                for e in errors
            )
        )
        self.seal(folder)
        return data, target

    def seal(self, folder):
        files = manifest(folder)
        files.pop("manifest.json", None)
        (folder / "manifest.json").write_text(
            json.dumps(dict(schema="output-location-manifest-v1", status="completed", files=files))
        )

    def read(self, folder, data, target):
        with patch("tilelynx.reporting.locations.catalog", return_value=[target]):
            return load(folder, data)

    def test_preview_links_copy_and_qualified_function(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            data, target = self.fixture(folder, 105)
            entry = self.read(folder, data, target)
            points = [dict(key="0:wb", compile=0, config=dict(writeback=dict(kernel="main")))]
            compiler = [
                dict(
                    compile=0,
                    provenance=dict(
                        operations=[
                            dict(id="s1", line=4, function="build.main"),
                            dict(id="s2", line=4, function="other.main2"),
                        ]
                    ),
                )
            ]
            view = project([entry], points, compiler)
            candidate = view[0]["result"]["preview"][0]["attribution"]["candidates"][0]
            self.assertEqual(candidate["ir_source_ids"], ["s1"])
            self.assertEqual(candidate["point_key"], "0:wb")
            self.assertNotIn(
                "point_key", entry["result"]["preview"][0]["attribution"]["candidates"][0]
            )
            self.assertEqual(len(view[0]["result"]["preview"]), 100)
            self.assertEqual(view[0]["result"]["anomalies"], 105)

    def test_changed_file_and_wrong_capture_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            data, target = self.fixture(folder)
            changed = copy.deepcopy(data)
            changed["run"]["run_id"] = "other"
            with self.assertRaisesRegex(ValueError, "belong"):
                self.read(folder, changed, target)
            changed = copy.deepcopy(data)
            changed["capture_hashes"] = {}
            with self.assertRaisesRegex(ValueError, "evidence"):
                self.read(folder, changed, target)
            (folder / "errors.jsonl").write_text("")
            with self.assertRaisesRegex(ValueError, "manifest"):
                self.read(folder, data, target)

    def test_short_scan_cannot_claim_a_full_result(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            data, target = self.fixture(folder)
            target["shape"] = [8192]
            path = folder / "location.json"
            summary = json.loads(path.read_text())
            summary.update(
                target=target,
                elements=8192,
                compare_mode="fail-fast",
                checked_elements=1,
                scan_complete=False,
                outcome="nonfinite_found",
            )
            path.write_text(json.dumps(summary))
            self.seal(folder)
            self.assertFalse(self.read(folder, data, target)["result"]["scan_complete"])
            for change in (
                dict(scan_complete=True),
                dict(compare_mode="full"),
                dict(checked_elements=0),
                dict(outcome="no_nonfinite_found"),
            ):
                path.write_text(json.dumps(dict(summary, **change)))
                self.seal(folder)
                with self.assertRaisesRegex(ValueError, "coverage"):
                    self.read(folder, data, target)

    def test_summary_count_preview_and_target_checked(self):
        for field, value in [
            ("anomalies", 2),
            ("preview", []),
            ("elements", 9),
            ("snapshot_complete", False),
        ]:
            with tempfile.TemporaryDirectory() as temp:
                folder = Path(temp)
                data, target = self.fixture(folder)
                summary = json.loads((folder / "location.json").read_text())
                summary[field] = value
                (folder / "location.json").write_text(json.dumps(summary))
                self.seal(folder)
                with self.assertRaises(ValueError):
                    self.read(folder, data, target)
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            data, target = self.fixture(folder)
            with self.assertRaisesRegex(ValueError, "target"):
                self.read(folder, data, dict(target, compile=1))

    def test_cross_launch_and_writeback_source_rejected(self):
        for field, value in [("launch", 1), ("line", 99), ("source", "other.py")]:
            with tempfile.TemporaryDirectory() as temp:
                folder = Path(temp)
                data, target = self.fixture(folder)
                row = json.loads((folder / "errors.jsonl").read_text())
                if field == "launch":
                    row[field] = value
                else:
                    row["attribution"]["candidates"][0][field] = value
                (folder / "errors.jsonl").write_text(json.dumps(row) + "\n")
                self.seal(folder)
                with self.assertRaisesRegex(ValueError, "identity"):
                    self.read(folder, data, target)

    def test_location_output_overlap_and_duplicates(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            capture = root / "capture"
            location = root / "location"
            capture.mkdir()
            location.mkdir()
            with self.assertRaisesRegex(ValueError, "separate"):
                generate(capture, location / "report", locations=[location])
            with self.assertRaisesRegex(ValueError, "duplicate"):
                generate(capture, root / "report", locations=[location, location])

    def test_partial_and_missing_ir_remain_explicit(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            data, target = self.fixture(folder)
            entry = self.read(folder, data, target)
            entry["result"]["preview"][0]["attribution"]["status"] = "incomplete"
            entry["result"]["preview"][0]["attribution"]["coverage"] = "incomplete"
            result = project([entry], [], [])[0]["result"]["preview"][0]["attribution"]
            self.assertEqual(result["status"], "incomplete")
            self.assertEqual(result["candidates"][0]["ir_source_ids"], [])
            self.assertIsNone(result["candidates"][0]["point_key"])


if __name__ == "__main__":
    unittest.main()
