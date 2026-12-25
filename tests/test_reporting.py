import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tilelynx.reporting.render import generate


class ReportingTests(unittest.TestCase):
    def test_unlaunched_writeback_survives_report_generation(self):
        writer = dict(
            id="WB0L1N0",
            mode="access",
            line=1,
            when="before",
            buffer="C",
            writeback=dict(kernel="unused", buffer="C"),
        )
        monitor = dict(schema=3, writebacks=[writer["writeback"]])
        run = dict(
            schema="source-unified-v3",
            run_id="a",
            sanitizer=None,
            status="partial",
            configured_points=[writer["id"]],
            launched_points=[],
            unlaunched_points=[writer["id"]],
            source_path="kernel.py",
            writebacks=monitor["writebacks"],
            coverage={},
        )
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            capture = root / "capture"
            (capture / "baseline/source").mkdir(parents=True)
            (capture / "instrumented").mkdir()
            (capture / "baseline/source/original.py").write_text("C[i] = x", encoding="utf-8")
            (capture / "records.jsonl").write_text("", encoding="utf-8")
            for name, obj in [
                ("run", run),
                ("monitor", monitor),
                ("instrumented/environment", {}),
                ("instrumented/request", dict(points=[writer])),
                ("instrumented/execution", dict(compiles=[])),
            ]:
                (capture / (name + ".json")).write_text(json.dumps(obj), encoding="utf-8")
            with patch("tilelynx.reporting.load.verify", return_value=[]):
                generate(capture, root / "report")
            result = json.loads((root / "report/report.json").read_text(encoding="utf-8"))
            (point,) = result["points"]
            self.assertEqual(result["monitor"], monitor)
            self.assertEqual(point["id"], writer["id"])
            self.assertEqual(point["config"]["writeback"]["kernel"], "unused")
            self.assertEqual(point["coverage"]["capture_integrity"], "unlaunched")
            self.assertEqual(point["accesses"], [])
            self.assertIn(writer["id"], (root / "report/report.html").read_text(encoding="utf-8"))
