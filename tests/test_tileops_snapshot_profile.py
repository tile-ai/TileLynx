"""Offline snapshot accounting for the two fixed-Op runner layouts."""

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).parent / "tileops"))
from profile_snapshots import profile


class SnapshotProfileTests(unittest.TestCase):
    def fixture(self, nested=False):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        case = root / "cases/demo"
        if nested:
            case /= "acceptance"
        row = dict(op="Demo", case_id="demo", files=[{}], elapsed_seconds=7)

        def write(path, data, second=0):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data), encoding="utf-8")
            os.utime(path, (1700000000 + second,) * 2)

        record = root / "results.json"
        write(record, [row])
        write(case / "case.json", dict(op="Demo"))
        write(case / "job.json", {})
        write(case / "discover-command.json", [], 1)
        base = case / "file-0"
        write(base / "capture-command.json", [], 2)
        for step, mode in enumerate(("baseline", "instrumented"), 3):
            worker = base / "capture" / mode
            write(worker / "execution.json", dict(launches=[dict(launch=0)]))
            for phase in ("before", "after"):
                items = []
                for i, (group, stride) in enumerate([(0, 1), (1, 0), (2, 1), (2, 1)]):
                    name = f"{phase}-{i}.bin"
                    items.append(
                        dict(
                            kind="tensor",
                            alias_group=group,
                            shape=[2],
                            stride=[stride],
                            file=name,
                            bytes=2,
                            sha256="same",
                        )
                    )
                    for parent in (base, base / "report/evidence"):
                        path = parent / "capture" / mode / "launches/0" / name
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_bytes(b"aa")
                write(worker / "launches/0" / f"{phase}.json", items + [dict(kind="scalar")])
            write(worker / "process.json", {}, step)
        write(base / "report-command.json", [], 5)
        write(base / "report/manifest.json", {}, 6)
        write(case / "result.json", row, 7)
        return record, case

    def test_both_runners_and_combined_record(self):
        for nested in (True, False):
            record, case = self.fixture(nested)
            result = profile(record)
            self.assertEqual(result["errors"], [])
            self.assertEqual(result["timed_cases"], 1)
            self.assertEqual(result["estimated_seconds"]["post_capture_checks"], 1)
            self.assertEqual(
                result["totals"],
                dict(
                    files=1,
                    snapshots=16,
                    snapshot_bytes=32,
                    report_snapshot_bytes=32,
                    unique_snapshot_bytes=2,
                    single_contiguous_bytes=8,
                    single_strided_bytes=8,
                    shared_group_bytes=16,
                    capture_file_bytes=32,
                    report_file_bytes=32,
                    unique_bytes_per_capture=2,
                ),
            )
            row = json.loads(record.read_text())[0]
            record.write_text(json.dumps(dict(results=[dict(row, artifact=str(case))])))
            self.assertEqual(profile(record), result)

    def test_count_hard_links_once_per_artifact(self):
        record, case = self.fixture()
        folder = case / "file-0/capture/baseline/launches/0"
        linked = folder / "after-0.bin"
        linked.unlink()
        os.link(folder / "before-0.bin", linked)
        totals = profile(record)["totals"]
        self.assertEqual(totals["capture_file_bytes"], 30)
        self.assertEqual(totals["report_file_bytes"], 32)
        self.assertEqual(totals["snapshot_bytes"], 32)

    def test_unreliable_timestamps_keep_byte_counts(self):
        record, case = self.fixture()
        os.utime(case / "file-0/report-command.json", (1700000001,) * 2)
        result = profile(record)
        self.assertEqual(result["timed_cases"], 0)
        self.assertEqual(result["totals"]["snapshot_bytes"], 32)

    def test_truncated_report_excludes_whole_case(self):
        record, case = self.fixture()
        copy = case / "file-0/report/evidence/capture/instrumented/launches/0/after-1.bin"
        copy.write_bytes(b"a")
        result = profile(record)
        self.assertEqual(result["cases"], 0)
        self.assertIn("unexpected length", result["errors"][0]["error"])
