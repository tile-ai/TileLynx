"""Offline comparisons with real CPU tensors and no device dependency."""

from contextlib import redirect_stdout
from io import StringIO
from itertools import chain
import json
import math
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import torch

from tilelynx.cli import main
from tilelynx.output_analysis.compare import scan
from tilelynx.reporting.load import load
from tilelynx.sampling import stages
from tilelynx.unified_analysis import check_launch


def spec(tensor, atol=0):
    return dict(tensor=tensor, atol=atol, rtol=0)


def probe_indices(shape):
    return list(chain.from_iterable(stages(shape, "sample")))


class SamplingTests(unittest.TestCase):
    def test_reproducible_bounded_probes_and_exhaustive_fallback(self):
        for shape in ([], [0, 7], [1], [255], [16, 16], [257], [4096], [4097], [2, 89, 71]):
            size = math.prod(shape)
            indices = probe_indices(shape)
            self.assertEqual(len(set(indices)), min(size, 4096))
            ordered = list(chain.from_iterable(stages(shape, "fail-fast")))
            self.assertEqual(ordered[: len(indices)], indices)
            self.assertEqual(sorted(ordered), list(range(size)))
        first = next(stages([1024, 2048], "sample"))
        self.assertEqual(len(first), 256)
        self.assertTrue({0, 2047, 1023 * 2048, 1024 * 2048 - 1, 512 * 2048 + 1024} <= set(first))
        self.assertEqual(len(probe_indices([10**12])), 4096)

    def test_locate_miss_then_sparse_error_and_complete_pass(self):
        size = 8192
        selected = set(probe_indices([size]))
        missed = next(i for i in range(size) if i not in selected)
        expected = dict(shape=[size], dtype="float32", values=[0.0] * size)
        actual = dict(shape=[size], dtype="float32", raw=bytearray(size * 4))
        struct.pack_into("<f", actual["raw"], missed * 4, 1.0)
        rows = []

        def run(mode, atol=0):
            return scan(actual, expected, atol=atol, rtol=0, emit=rows.append, compare_mode=mode)

        result = run("sample")
        self.assertEqual(
            (result["outcome"], result["checked_elements"], rows), ("sample_clean", 4096, [])
        )
        result = run("fail-fast")
        self.assertEqual(
            (result["outcome"], rows[0]["index"], result["checked_elements"]),
            ("mismatch", missed, 4097),
        )
        self.assertFalse(result["scan_complete"])
        self.assertEqual(run("fail-fast", 1)["checked_elements"], size)
        self.assertEqual(run("full", 1)["outcome"], "matched")

    def test_nonfinite_and_same_sign_infinity(self):
        actual = dict(shape=[100, 100], dtype="float32", raw=struct.pack("<f", math.inf) * 10000)
        for mode in ("sample", "fail-fast"):
            rows = []
            result = scan(actual, None, atol=0, rtol=0, emit=rows.append, compare_mode=mode)
            self.assertEqual(
                (result["checked_elements"], len(rows), rows[0]["coordinates"]), (1, 1, [0, 0])
            )
            self.assertEqual(result["special_values"]["posinf"], 1)
            expected = dict(shape=[100, 100], dtype="float64", values=[math.inf] * 10000)
            expected["values"][-1] = -math.inf
            result = scan(actual, expected, atol=0, rtol=0, emit=rows.append, compare_mode=mode)
            self.assertEqual((result["checked_elements"], rows[-1]["coordinates"]), (2, [99, 99]))

    def test_analyze_checks_outputs_before_expanding_large_inputs(self):
        weights = torch.zeros(8192)
        actual = torch.zeros((100, 200)).T
        expected = torch.zeros_like(actual)
        actual[-1, -1] = 1
        for mode in ("sample", "fail-fast"):
            result = check_launch([weights, actual], [spec(weights), spec(expected)], 1, mode)
            self.assertEqual(
                result["first_error"],
                dict(target="output:0", coordinates=[199, 99], actual=1.0, expected=0.0),
            )
            self.assertEqual(result["checked_elements"], 258)
            self.assertFalse(result["scan_complete"])

    def test_analyze_strict_types_empty_tolerance_and_unsampled_fallback(self):
        expected = torch.full((8192,), 2**63 - 1, dtype=torch.int64)
        actual = expected.clone()
        missed = min(set(range(8192)) - set(probe_indices([8192])))
        actual[missed] -= 1
        self.assertIsNone(check_launch([actual], [spec(expected)], 0, "sample")["first_error"])
        error = check_launch([actual], [spec(expected)], 0, "fail-fast")["first_error"]
        self.assertEqual((error["coordinates"], error["actual"]), ([missed], 2**63 - 2))
        with self.assertRaises(ValueError):
            check_launch([actual], [spec(expected, 0.1)], 0, "sample")
        with self.assertRaises(ValueError):
            check_launch([actual], [spec(expected[:1])], 0, "sample")
        values = [torch.empty(0), torch.tensor(1.125), torch.tensor([True])]
        refs = [spec(values[0]), spec(torch.tensor(1.0), 0.125), spec(values[2])]
        self.assertTrue(check_launch(values, refs, 0, "sample")["scan_complete"])
        self.assertIsNone(check_launch(values, refs, 0, "fail-fast")["first_error"])

    def test_analyze_cli_and_offline_report_agree_on_partial_and_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            capture = root / "capture"
            for path, value in {
                "run.json": json.dumps(
                    dict(
                        schema="source-unified-v3",
                        run_id="r",
                        status="passed",
                        configured_points=[],
                        launched_points=[],
                        coverage={},
                        sanitizer=None,
                    )
                ),
                "records.jsonl": "",
                "monitor.json": "{}",
                "baseline/source/original.py": "",
                "instrumented/environment.json": "{}",
                "instrumented/execution.json": "{}",
            }.items():
                file = capture / path
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text(value)
            ref = root / "ref.py"
            ref.write_text(
                "import torch\ndef reference(inputs, points):\n"
                "    return dict(points={}, arguments_after=[], outputs=[dict(tensor=torch.zeros(8192),atol=0,rtol=0)])\n"
            )
            contracts = [dict(launch=0, points=[])]
            for name, mode, bad, code, verdict in [
                ("partial", "sample", False, 3, None),
                ("bad", "fail-fast", True, 2, False),
                ("clean", "fail-fast", False, 0, True),
            ]:
                actual = torch.zeros(8192)
                if bad:
                    actual[-1] = 1.0
                dest = root / name
                argv = [
                    "tilelynx",
                    "analyze",
                    str(capture),
                    "--reference",
                    str(ref),
                    "--output",
                    str(dest),
                    "--compare-mode",
                    mode,
                ]
                with (
                    patch("sys.argv", argv),
                    patch("tilelynx.runtime.unified_evidence.verify", return_value=contracts),
                    patch("tilelynx.unified_analysis.load_values", side_effect=[[], [actual]]),
                    redirect_stdout(StringIO()) as log,
                ):
                    if code:
                        with self.assertRaises(SystemExit) as exit_:
                            main()
                        self.assertEqual(exit_.exception.code, code)
                    else:
                        main()
                self.assertIs(json.loads(log.getvalue())["matched"], verdict)
                with patch("tilelynx.reporting.load.verify", return_value=contracts):
                    self.assertIs(load(capture, dest)["analysis"]["matched"], verdict)
                    if verdict is None:
                        file = dest / "analysis.json"
                        file.write_text(
                            json.dumps(dict(json.loads(file.read_text()), matched=True))
                        )
                        with self.assertRaisesRegex(ValueError, "aggregate"):
                            load(capture, dest)
