"""Differential checks against the standard-library reader and scalar semantics."""

import math
import struct
import unittest
from unittest.mock import patch

import numpy as np
import torch

from tilelynx.output_analysis.compare import scan
from tilelynx.sampling import BLOCK_SIZE, stages
from tilelynx.unified_analysis import check_launch, compare_value


N = BLOCK_SIZE + 301


def compare(actual, expected, mode="full", atol=0, rtol=0):
    rows = []
    result = scan(actual, expected, atol=atol, rtol=rtol, emit=rows.append, compare_mode=mode)
    return result, rows


def tensor(data, dtype=None):
    return dict(shape=list(data.shape), dtype=dtype or data.dtype.name, raw=data.tobytes())


def reference(data):
    return dict(shape=list(data.shape), dtype=data.dtype.name, values=data.ravel().tolist())


def spec(expected, atol=0.0, rtol=0.0):
    return dict(tensor=expected, atol=atol, rtol=rtol)


class BlockComparisonTests(unittest.TestCase):
    def parity(self, actual, expected, **options):
        with patch("tilelynx.output_analysis.blocks._numpy", return_value=None):
            scalar = compare(actual, expected, **options)
        with patch("tilelynx.output_analysis.blocks._numpy", return_value=np) as backend:
            vector = compare(actual, expected, **options)
            backend.assert_called_once()
        self.assertEqual(vector, scalar)
        return vector

    def test_integer_reference_at_vector_threshold(self):
        for count in (32767, 32768, BLOCK_SIZE + 1):
            actual = tensor(np.full(count, 2**53, dtype="<f4"))
            expected = dict(shape=[count], dtype="float64", values=[2**53] * count)
            expected["values"][-1] += 1
            check = self.parity if count >= 32768 else compare
            result, rows = check(actual, expected)
            self.assertEqual(
                (result["anomalies"], rows[0]["index"], rows[0]["abs_error"]), (1, count - 1, 1)
            )
            result, rows = check(actual, expected, atol=1)
            self.assertEqual((result["max_abs_error"], rows), (1, []))

    def test_integer_reference_outside_fail_fast_sample(self):
        remaining = list(stages([N], "fail-fast"))[-1]
        bad = next(i for i in remaining if i >= BLOCK_SIZE)
        actual = tensor(np.full(N, -(2**53), dtype="<f8"))
        expected = dict(shape=[N], dtype="float64", values=[-(2**53)] * N)
        expected["values"][bad] -= 1
        result, rows = self.parity(actual, expected, mode="fail-fast")
        self.assertEqual((rows[0]["index"], result["max_abs_error"]), (bad, 1))

    def test_mixed_precision_specials_and_raw_bits_across_blocks(self):
        a = np.linspace(-1, 1, N, dtype="<f4")
        e = a.astype("<f8") + 1e-8
        a[:6] = [np.nan, np.inf, -np.inf, 0.0, -0.0, np.inf]
        e[:6] = [np.nan, np.inf, 1.0, 0.0, 1.0, -np.inf]
        e[BLOCK_SIZE - 1 : BLOCK_SIZE + 1] = 0
        e[-1] = np.nan
        result, rows = self.parity(tensor(a), reference(e), atol=1e-7, rtol=1e-6)
        self.assertEqual(
            [r["index"] for r in rows], [0, 2, 4, 5, BLOCK_SIZE - 1, BLOCK_SIZE, N - 1]
        )
        self.assertEqual(rows[2]["actual_bits"], "0x80000000")
        self.assertEqual(result["special_values"], dict(nan=1, posinf=2, neginf=1))
        self.parity(tensor(a), None)

    def test_tolerances_zero_denominator_and_maxima_for_matching_elements(self):
        a = np.ones(N, dtype="<f2")
        e = a.astype("<f8")
        a[0], e[0] = 0.0, 0.0
        a[200] = 1.125
        e[-1] = math.nextafter(1.0, 0.0)
        result, _ = self.parity(tensor(a), reference(e), atol=0.125)
        self.assertEqual((result["outcome"], result["max_abs_error"]), ("matched", 0.125))
        e[200] = math.nextafter(1.0, 0.0)
        self.assertEqual(self.parity(tensor(a), reference(e), atol=0.125)[0]["anomalies"], 1)
        e[-1] = 0.0
        self.assertEqual(
            self.parity(tensor(a), reference(e), atol=1)[0]["max_relative_error"], "+Inf"
        )

    def test_signaling_nan_keeps_payload_under_strict_numpy_errors(self):
        a = np.zeros(N, dtype="<f4")
        a.view("<u4")[123] = 0x7F800001
        with np.errstate(all="raise"):
            result, rows = self.parity(tensor(a), reference(np.zeros(N)))
            self.assertEqual(result["special_values"]["nan"], 1)
            self.assertEqual(rows[0]["actual_bits"], "0x7f800001")
            self.assertEqual(np.geterr()["invalid"], "raise")

    def test_fail_fast_excludes_already_probed_positions_and_later_outliers(self):
        plan = list(stages([N], "fail-fast"))[-1]
        first, second, third = [i for i in plan if i >= BLOCK_SIZE][:3]
        a = np.ones(N, dtype="<f4")
        e = np.ones(N, dtype="<f8")
        a[first], a[second], a[third] = 1.125, 3.0, np.nan
        result, rows = self.parity(tensor(a), reference(e), mode="fail-fast", atol=0.125)
        self.assertEqual((rows[0]["index"], result["max_abs_error"]), (second, 2.0))
        self.assertEqual(result["special_values"]["nan"], 0)
        self.assertEqual(result["checked_elements"], N - sum(i > second for i in plan))
        check = check_launch(
            [torch.from_numpy(a)], [spec(torch.from_numpy(e), 0.125)], 0, "fail-fast"
        )
        self.assertEqual(check["first_error"]["coordinates"], [second])
        self.assertEqual(check["checked_elements"], result["checked_elements"])

    def test_integer_extremes_and_bfloat16(self):
        for dtype in ("int64", "uint64", "bool"):
            with self.subTest(dtype=dtype):
                maximum = True if dtype == "bool" else np.iinfo(dtype).max
                a = np.full(N, maximum, dtype=dtype)
                e = a.copy()
                e[-1] = maximum - 1
                result, rows = self.parity(tensor(a), reference(e))
                self.assertEqual((result["max_abs_error"], rows[0]["abs_error"]), (1, 1))
        words = np.full(N, 0x3F80, dtype="<u2")
        words[-2:] = [0xBF80, 0x7FC1]
        self.parity(tensor(words, "bfloat16"), reference(np.ones(N, dtype="<f4")))

    def test_float64_overflow_pass_and_failure(self):
        a = np.zeros(N, dtype="<f8")
        a[-1] = 1.7e308
        e = -a
        for rtol, should_match in [(1.5, False), (2.0, True)]:
            result, _ = self.parity(tensor(a), reference(e), rtol=rtol)
            self.assertEqual(result["outcome"] == "matched", should_match)
            self.assertEqual(result["max_relative_error"], 2.0)
            x, y = torch.from_numpy(a), spec(torch.from_numpy(e), rtol=rtol)
            self.assertEqual(compare_value(x, y), should_match)
            self.assertEqual(
                check_launch([x], [y], 0, "fail-fast")["first_error"] is None, should_match
            )

    def test_transposed_torch_views_mixed_precision_and_block_boundaries(self):
        x = torch.arange(512 * 257, dtype=torch.float32).reshape(512, 257).T
        y = x.double()
        self.assertTrue(compare_value(x, spec(y)))
        for index in (BLOCK_SIZE - 1, BLOCK_SIZE, x.numel() - 1):
            coord = divmod(index, x.shape[1])
            y[coord] += 0.125
            self.assertTrue(compare_value(x, spec(y, 0.125)))
            self.assertFalse(compare_value(x, spec(y, 0.124)))
            y[coord] -= 0.125
        x[0, 0] = y[0, 0] = math.inf
        self.assertTrue(compare_value(x, spec(y)))
        x[-1, -1] = y[-1, -1] = math.nan
        self.assertFalse(compare_value(x, spec(y)))

    def test_dense_mismatches_large_pool_and_successful_fallback(self):
        a = torch.zeros(N)
        e = torch.ones(N)
        with patch("torch.get_num_threads", return_value=32):
            self.assertFalse(compare_value(a, spec(e)))
            clean = check_launch([a], [spec(a)], 0, "fail-fast")
            self.assertEqual((clean["checked_elements"], clean["first_error"]), (N, None))
        result, rows = compare(tensor(a.numpy()), reference(e.numpy()))
        self.assertEqual((result["anomalies"], len(result["preview"])), (N, 100))
        self.assertEqual([row["index"] for row in rows], list(range(N)))

    def test_noncontiguous_low_precision_and_unsigned_gathers(self):
        for dtype in (torch.float8_e4m3fn, torch.uint64):
            a = torch.zeros((257, 512), dtype=torch.int32)
            a[-1, -1] = 1
            view = a.to(dtype).T
            self.assertTrue(compare_value(view, spec(view.clone())))
            self.assertFalse(compare_value(view, spec(torch.zeros_like(view))))

    def test_small_probes_and_fp8_do_not_require_numpy(self):
        with patch("tilelynx.output_analysis.blocks._numpy", side_effect=AssertionError):
            actual = dict(shape=[N], dtype="float8_e4m3fn", raw=bytes(N - 1) + b"\x7f")
            self.assertEqual(compare(actual, None)[1][0]["index"], N - 1)
            actual = dict(shape=[N], dtype="float32", raw=struct.pack("<f", 1.0) * N)
            self.assertEqual(compare(actual, None, mode="sample")[0]["outcome"], "sample_clean")
            self.assertEqual(compare(tensor(np.ones(10)), None)[0]["checked_elements"], 10)
