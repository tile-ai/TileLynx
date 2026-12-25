import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tilelynx.diagnostics.values import samples, summarize, identity
from tilelynx.diagnostics.operations import describe, checks
from tilelynx.reporting.model import portable
from tilelynx.reporting.render import html, generate
from tilelynx.reporting.load import load
from tilelynx.reporting.build import build
from tilelynx.unified_analysis import analyze


def record(number, dtype="float32", **extra):
    bits = (
        struct.unpack("<I", struct.pack("<f", number))[0] if dtype == "float32" else number % 2**64
    )
    return dict(
        launch=0,
        compile=0,
        point="p",
        block=[0, 0, 0],
        thread=0,
        visit=0,
        coordinates=[],
        ordinals=[],
        index=0,
        dtype=dtype,
        bits=bits,
        **extra,
    )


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

    def test_writeback_only_monitor_without_points(self):
        monitor = dict(schema=3, writebacks=[dict(kernel="main", buffer="C")])
        point = dict(
            id="writer",
            mode="access",
            line=1,
            when="before",
            buffer="C",
            access=dict(dtype="float8_e4m3", memory_scope="global"),
        )
        data = dict(
            records=[],
            accesses=[],
            analysis=None,
            comparisons={},
            contracts=[dict(launch=0, compile=0, points=[point])],
            run=dict(
                source_path="kernel.py",
                unlaunched_points=[],
                coverage={"0": {"writer": dict(capture_integrity="complete")}},
            ),
            monitor=monitor,
            execution=dict(compiles=[]),
            source="C[i] = x",
            environment={},
        )
        model = build(data)
        self.assertEqual([p["id"] for p in model["points"]], ["writer"])
        self.assertEqual(
            model["points"], build(dict(data, monitor=dict(monitor, points=[])))["points"]
        )
        self.assertNotIn("points", monitor)

    def test_summary_retains_checks_without_element_examples(self):
        points = [
            dict(
                id="p",
                line=1,
                when="before",
                buffer="x",
                shape=[],
                dtype="float32",
                level="summary",
            ),
            dict(id="q", line=1, when="after", buffer="y", shape=[], dtype="float32"),
        ]
        rows = [record(1e5), dict(record(math.inf), point="q")]
        rows[0]["point"] = "p"
        data = dict(
            records=rows,
            accesses=[],
            analysis=None,
            comparisons={},
            contracts=[dict(launch=0, compile=0, points=points)],
            run=dict(
                source_path="kernel.py",
                unlaunched_points=[],
                coverage={"0": {p["id"]: dict(capture_integrity="complete") for p in points}},
            ),
            monitor=dict(points=points),
            execution=dict(compiles=[]),
            source="y = T.cast(x, 'float32')",
            environment={},
        )
        model = build(data)
        self.assertEqual(model["numeric_summary"]["samples"], 2)
        a, b = model["points"]
        self.assertEqual(a["summary"]["minimum"], 1e5)
        self.assertEqual(a["values"], [])
        self.assertEqual(b["values"][0]["actual"], "+Inf")
        (op,) = model["operations"]
        self.assertEqual(op["finite_to_inf"], 1)
        self.assertEqual(op["examples"], [])
        self.assertIsNone(op["first_finite_to_inf"])
        self.assertEqual(len(data["records"]), 2)

    def test_level_selection(self):
        from tilelynx.instrument import Unsupported
        from tilelynx.source_analysis.control_flow import prepare

        source = "def kernel():\n    with T.Kernel(1, threads=32):\n        y = x[i]\n"
        point = dict(id="p", line=3, when="before", buffer="x", block=[0, 0, 0], loops=[])

        def plan(**fields):
            return prepare(
                source, dict(schema=3, source="kernel.py", points=[dict(point, **fields)])
            )[0]

        self.assertNotIn("level", plan())
        for level in ("full", "summary", "selected"):
            self.assertEqual(plan(level=level)["level"], level)
        for fields in [
            dict(level="full", buffer="x[i]"),
            dict(level="full", region=[[0, 1, 1]]),
            dict(level="summary", mode="access"),
            dict(level="typo"),
            dict(level=None),
        ]:
            with self.subTest(fields=fields), self.assertRaises(Unsupported):
                plan(**fields)

    def test_partial_and_unlaunched_keep_missing_values(self):
        point = dict(
            id="p", line=1, when="after", buffer="x", shape=[], dtype="float32", scope="local.var"
        )
        data = dict(
            records=[],
            accesses=[],
            analysis=None,
            comparisons={},
            contracts=[dict(launch=0, compile=0, points=[point])],
            run=dict(
                status="partial",
                source_path="kernel.py",
                unlaunched_points=["later"],
                coverage={"0": {"p": dict(capture_integrity="partial", truncated=True)}},
            ),
            monitor=dict(points=[point, dict(point, id="later")]),
            execution=dict(compiles=[]),
            source="x = 1",
            environment={},
        )
        model = build(data)
        self.assertEqual(model["analysis"]["status"], "not_provided")
        self.assertEqual(model["points"][0]["coverage"]["capture_integrity"], "partial")
        self.assertEqual(model["points"][1]["coverage"]["capture_integrity"], "unlaunched")
        self.assertEqual(model["points"][1]["values"], [])
        self.assertEqual(model["numeric_summary"]["samples"], 0)
        self.assertIsNone(model["numeric_summary"]["minimum"])

    def test_exact_int64_and_special_values(self):
        r = record(2**63 - 1, "int64")
        row = samples([r], {identity(r): dict(expected=2**63 - 2, matched=False)})[0]
        self.assertEqual(row["abs_error"], 1)
        self.assertEqual(portable(row)["actual"], str(2**63 - 1))
        rows = samples([record(x) for x in (math.nan, math.inf, -math.inf, 2)], {})
        summary = summarize(rows)
        self.assertEqual(
            (summary["nan"], summary["posinf"], summary["neginf"], summary["finite"]), (1, 1, 1, 1)
        )
        self.assertEqual(summary["minimum"], 2)

    def test_reference_zero_and_nonfinite_comparison(self):
        for actual, expected, absolute, relative in [
            (1, 0, 1, "+Inf"),
            (0, 0, 0, 0),
            (math.inf, "+Inf", 0, 0),
            (math.nan, "NaN", None, None),
        ]:
            r = record(actual)
            row = samples([r], {identity(r): dict(expected=expected, matched=False)})[0]
            self.assertEqual((row["abs_error"], row["relative_error"]), (absolute, relative))

    def test_operation_checks_require_explicit_operand_observations(self):
        op = describe("y = a / denominator", 1)
        point = dict(
            launch=0,
            line=1,
            mode="value",
            when="before",
            buffer="denominator",
            shape=[],
            operation=op,
            dtype="float32",
            values=samples([record(0)], {}),
        )
        result = checks([point], 1e-8)
        self.assertEqual((result[0]["status"], result[0]["signals"]), ("observed", 1))
        point["when"] = "after"
        self.assertEqual(checks([point], 1e-8)[0]["status"], "not_collected")
        point.update(
            when="before",
            operation=describe("y = T.sqrt(denominator)", 1),
            values=samples([record(-1)], {}),
        )
        self.assertEqual(checks([point], 1e-8)[0]["signals"], 1)

    def test_conversion_pairing_does_not_cross_visits(self):
        operation = describe("y = T.cast(x, 'float16')", 1)
        a = dict(
            launch=0,
            line=1,
            mode="value",
            when="before",
            buffer="x",
            shape=[],
            operation=operation,
            dtype="float32",
            values=samples([record(1.0001)], {}),
        )
        b = dict(a, when="after", buffer="y", dtype="float16", values=samples([record(1)], {}))
        result = checks([a, b], 1e-8)[0]
        self.assertEqual(result["samples"], 1)
        self.assertGreater(result["max_abs_change"], 0)
        b["values"][0]["visit"] = 1
        self.assertEqual(checks([a, b], 1e-8)[0]["status"], "not_collected")

    def test_direct_cast_argument_order(self):
        expected = describe("y = T.cast(x, 'float16')", 1)["conversion"]
        for expr in (
            "T.Cast('float16', x)",
            "T.Cast(dtype='float16', value=x)",
            "T.Cast('float16', value=x)",
        ):
            self.assertEqual(describe(f"y = {expr}", 1)["conversion"], expected)
        for expr in (
            "T.Cast(x)",
            "T.Cast(*args)",
            "T.Cast('float16', x) + 1",
            "other.Cast('float16', x)",
        ):
            self.assertIsNone(describe(f"y = {expr}", 1)["conversion"])

    def test_conversion_preserves_integer_difference(self):
        for sign in (1, -1):
            x = sign * (2**53 + 1)
            a = dict(
                launch=0,
                line=1,
                mode="value",
                shape=[],
                when="before",
                buffer="x",
                operation=describe("y = T.cast(x, 'float32')", 1),
                dtype="int64",
                values=samples([record(x, "int64")], {}),
            )
            b = dict(
                a, when="after", buffer="y", dtype="float32", values=samples([record(float(x))], {})
            )
            (result,) = checks([a, b], 1e-8)
            self.assertEqual(result["max_abs_change"], 1)
            self.assertEqual(result["examples"][0]["abs_change"], 1)

    def test_conversion_transitions_beyond_example_limit(self):
        def rows(numbers, dtype="float32"):
            fmt = "<e" if dtype == "float16" else "<f"
            return samples(
                [
                    dict(
                        record(0),
                        thread=i,
                        dtype=dtype,
                        bits=int.from_bytes(struct.pack(fmt, x), "little"),
                    )
                    for i, x in enumerate(numbers)
                ],
                {},
            )

        a = dict(
            launch=0,
            line=1,
            mode="value",
            shape=[],
            when="before",
            buffer="x",
            operation=describe("y = T.cast(x, 'float16')", 1),
            dtype="float32",
            values=rows([1] * 20 + [math.inf, math.nan, 0, 1e6, -1e6, 1e-12]),
        )
        b = dict(
            a,
            when="after",
            buffer="y",
            dtype="float16",
            values=rows([1] * 20 + [math.inf, math.nan, -0.0, math.inf, -math.inf, 0.0], "float16"),
        )
        (result,) = checks([a, b], 1e-8)
        self.assertEqual((result["finite_to_inf"], result["nonzero_to_zero"]), (2, 1))
        self.assertEqual(len(result["examples"]), 20)
        self.assertEqual(result["first_finite_to_inf"]["before"]["thread"], 23)
        self.assertEqual(result["first_finite_to_inf"]["after"]["actual"], "+Inf")
        self.assertEqual(result["first_nonzero_to_zero"]["after"]["thread"], 25)
        self.assertEqual(result["max_abs_change"], a["values"][-1]["actual"])

    def test_script_injection_and_large_integer_serialization(self):
        payload = {"source": "</script><script>window.injected=true</script>", "n": 2**64 - 1}
        document = html(portable(payload))
        self.assertNotIn(payload["source"], document)
        self.assertIn("\\u003c/script\\u003e", document)
        self.assertIn('"18446744073709551615"', document)
        self.assertNotIn('src="https://', document)

    def test_output_separation_and_thresholds(self):
        with tempfile.TemporaryDirectory() as temp:
            capture = Path(temp) / "capture"
            capture.mkdir()
            for output in (capture, capture / "report", Path(temp)):
                with self.assertRaises(ValueError):
                    generate(capture, output)
            with self.assertRaises(ValueError):
                generate(capture, Path(temp) / "report", near_zero=-1)

    def test_no_tilelang_or_torch_imported(self):
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from tilelynx.reporting.render import generate; import sys; assert 'torch' not in sys.modules and 'tilelang' not in sys.modules and 'tvm' not in sys.modules",
            ],
            check=True,
        )

    def test_analysis_from_another_capture_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            capture = Path(temp) / "capture"
            analysis = Path(temp) / "analysis"
            capture.mkdir()
            analysis.mkdir()
            (capture / "run.json").write_text(
                json.dumps(dict(schema="source-unified-v3", run_id="a", sanitizer=None))
            )
            (capture / "records.jsonl").write_text("")
            (analysis / "analysis.json").write_text(
                json.dumps(dict(schema="unified-analysis-v3", status="completed", run_id="b"))
            )
            with patch("tilelynx.reporting.load.verify", return_value=[]):
                with self.assertRaisesRegex(ValueError, "belong"):
                    load(capture, analysis)

    def test_analyze_report_round_trip_with_shared_logical_keys(self):
        point = dict(
            id="p",
            line=1,
            buffer="x",
            when="after",
            dtype="float64",
            coordinate_count=0,
            ordinal_count=0,
        )
        contracts = [dict(launch=0, compile=0, points=[point])]
        run = dict(
            schema="source-unified-v3",
            run_id="a",
            sanitizer=None,
            status="passed",
            configured_points=["p"],
            launched_points=["p"],
            unlaunched_points=[],
            coverage={"0": {"p": {}}},
            source_path="kernel.py",
        )
        records = []
        for index, number in enumerate([float(2**53), 1.7e308, 9.0]):
            bits = int.from_bytes(struct.pack("<d", number), "little")
            for thread in range(2):
                records.append(
                    dict(record(0), dtype="float64", bits=bits, index=index, thread=thread)
                )
        spec = dict(
            schema=3,
            key="logical",
            dtype="float64",
            atol=0,
            rtol=0,
            samples=[
                dict(coordinates=[], ordinals=[], index=i, value=v)
                for i, v in [(0, 2**53 + 1), (1, -1.7e308), (3, 0)]
            ],
        )
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            capture, analysis, reference = (
                root / "capture",
                root / "analysis",
                root / "reference.py",
            )
            (capture / "baseline/source").mkdir(parents=True)
            (capture / "instrumented").mkdir()
            (capture / "baseline/source/original.py").write_text("x = 1")
            (capture / "run.json").write_text(json.dumps(run))
            (capture / "monitor.json").write_text(json.dumps(dict(points=[point])))
            (capture / "instrumented/environment.json").write_text("{}")
            (capture / "instrumented/execution.json").write_text('{"compiles":[]}')
            (capture / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
            reference.write_text(
                "def reference(inputs, points):\n"
                f"    return dict(points=dict(p={spec!r}), arguments_after=[], outputs=[])\n"
            )
            with (
                patch("tilelynx.runtime.unified_evidence.verify", return_value=contracts),
                patch("tilelynx.unified_analysis.load_values", return_value=[]),
            ):
                result = analyze(capture, reference, analysis)
            self.assertFalse(result["matched"])
            summary = result["launches"][0]["comparisons"][0]
            self.assertEqual(
                (len(summary["missing_keys"]), len(summary["unexpected_keys"])), (1, 1)
            )
            self.assertEqual(summary["mismatches"], 7)  # Six failed records and one missing key.
            with patch("tilelynx.reporting.load.verify", return_value=contracts):
                generate(capture, root / "report", analysis)
                model = json.loads((root / "report/report.json").read_text(encoding="utf-8"))
                values = model["points"][0]["values"]
                self.assertEqual(
                    [v["abs_error"] for v in values], [1, 1, "+Inf", "+Inf", None, None]
                )
                self.assertEqual(values[2]["relative_error"], 2)
                summary["mismatches"] -= 1
                (analysis / "analysis.json").write_text(json.dumps(result))
                with self.assertRaisesRegex(ValueError, "summary differs"):
                    load(capture, analysis)


if __name__ == "__main__":
    unittest.main()
