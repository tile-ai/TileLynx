import json
import math
import os
import unittest
from unittest.mock import patch

from tilelynx.numerics import compare, coordinates, finite_tolerance, scalar_error


def data(values, shape=None, dtype="float32"):
    return dict(
        values=values,
        bits=[0] * len(values),
        shape=shape if shape is not None else [len(values)],
        dtype=dtype,
    )


class NumericTests(unittest.TestCase):
    def test_streaming_summary_matches_full_rows_across_blocks(self):
        import tempfile
        import torch
        from tilelynx.numerics import check_output, tensor_data
        from tilelynx.tensor_comparison import tensor_block

        for name in ("int64", "uint8", "float32", "float8_e4m3fn", "float8_e5m2"):
            with self.subTest(dtype=name), tempfile.TemporaryDirectory() as folder:
                a = torch.arange(63).reshape(7, 9).T.to(getattr(torch, name))
                if a.is_floating_point():
                    a = a.float()
                    a[-1, -2:] = torch.tensor([math.nan, math.inf])
                    a = a.to(getattr(torch, name))
                b = torch.zeros_like(a)
                expected, _ = compare(tensor_data(a), tensor_data(b), 0, 0)
                with (
                    patch.dict(os.environ, TLDBG_OUTPUT=folder),
                    patch("tilelynx.numerics._CHECK_BLOCK", 5),
                    patch("tilelynx.tensor_comparison.tensor_block", wraps=tensor_block) as blocks,
                    patch(
                        "tilelynx.numerics.tensor_data",
                        side_effect=AssertionError("full materialization"),
                    ),
                    patch("tilelynx.numerics.coordinates", wraps=coordinates) as coords,
                ):
                    self.assertEqual(check_output(a, b, atol=0, rtol=0), expected)
                    self.assertEqual(blocks.call_count, 2 * math.ceil(a.numel() / 5))
                    self.assertTrue(
                        all(call.args[2] - call.args[1] <= 5 for call in blocks.call_args_list)
                    )
                    self.assertEqual(coords.call_count, 20)
                    self.assertGreater(expected["mismatches"], 20)

    @patch.dict(os.environ, {}, clear=False)
    def test_driver_and_offline_agree_on_small_integer_and_fp8_outputs(self):
        import torch
        from tilelynx.numerics import check_output, tensor_data
        from tilelynx.unified_analysis import compare_value

        os.environ.pop("TLDBG_OUTPUT", None)
        for name in ("int8", "uint8", "int16", "float8_e4m3fn", "float8_e5m2"):
            with self.subTest(dtype=name):
                actual = torch.tensor([[0, 1], [2, 3]]).to(getattr(torch, name)).T
                expected = actual.float() if actual.is_floating_point() else actual.clone()
                spec = dict(tensor=expected, atol=0, rtol=0)
                self.assertTrue(compare_value(actual, spec))
                self.assertTrue(check_output(actual, expected, atol=0, rtol=0)["passed"])
                expected[1, 0] = 0
                self.assertFalse(compare_value(actual, spec))
                with self.assertRaisesRegex(AssertionError, "1 elements"):
                    check_output(actual, expected, atol=0, rtol=0)
                if not actual.is_floating_point():
                    with self.assertRaises(ValueError):
                        check_output(actual, actual, atol=1, rtol=0)
                    with self.assertRaises(ValueError):
                        check_output(actual, actual.int(), atol=0, rtol=0)
        special = torch.tensor([0x80, 0x7C, 0xFF], dtype=torch.uint8).view(torch.float8_e5m2)
        data = tensor_data(special)
        self.assertEqual(data["bits"], [0x80, 0x7C, 0xFF])
        self.assertEqual(data["values"][1], math.inf)
        self.assertTrue(math.isnan(data["values"][2]))
        self.assertEqual(tensor_data(torch.tensor(-1, dtype=torch.int8))["bits"], [255])

    def test_reference_relative_boundary(self):
        self.assertTrue(scalar_error(1.125, 1.0, 0, 0.125)[0])
        self.assertFalse(scalar_error(math.nextafter(1.125, math.inf), 1.0, 0, 0.125)[0])
        self.assertFalse(scalar_error(2.0, 1.0, 0, 0.5)[0])

    def test_integer_reference_survives_binary64_rounding(self):
        for sign in (1, -1):
            expected = sign * (2**53 + 1)
            actual = float(expected)
            self.assertEqual(scalar_error(actual, expected, 0, 0)[:2], (False, 1))
            self.assertEqual(scalar_error(actual, expected, 1, 0)[:2], (True, 1))
            self.assertEqual(scalar_error(expected, actual, 0, 0)[:2], (False, 1))

    def test_driver_finite_difference_and_limit_overflow(self):
        for rtol, passed in [(0, False), (1.1, False), (math.nextafter(2.0, 0), False), (2, True)]:
            with self.subTest(rtol=rtol):
                summary, rows = compare(
                    data([1.7e308], dtype="float64"), data([-1.7e308], dtype="float64"), 0, rtol
                )
                self.assertIs(summary["passed"], passed)
                self.assertEqual(rows[0]["abs_error"], "+Inf")
                self.assertEqual(rows[0]["relative_error"], 2)
                self.assertEqual(rows[0]["kind"], "finite")

    def test_zero_special_values(self):
        s, rows = compare(
            data([0.0, -0.0, 1.0, math.nan, math.inf, -math.inf, math.inf]),
            data([-0.0, 0.0, 0.0, math.nan, math.inf, math.inf, 1.0]),
            0,
            0,
        )
        self.assertEqual(s["mismatches"], 4)
        self.assertEqual(
            [r["matched"] for r in rows], [True, True, False, False, True, False, False]
        )
        self.assertEqual(rows[2]["relative_error"], "+Inf")
        self.assertIsNone(rows[3]["abs_error"])
        self.assertEqual(s["special_values"]["actual"], dict(nan=1, posinf=2, neginf=1))
        json.loads(json.dumps([s, rows], allow_nan=False))

    def test_int32_extremes_and_coordinates(self):
        s, rows = compare(
            data([-2147483648, 2147483647, 1, 2], [2, 2], "int32"),
            data([2147483647, 2147483647, 1, 3], [2, 2], "int32"),
            0,
            0,
        )
        self.assertEqual(s["max_abs_error"], 4294967295)
        self.assertEqual([r["coordinates"] for r in s["first_mismatches"]], [[0, 0], [1, 1]])
        self.assertEqual(coordinates(5, [2, 3]), [1, 2])
        self.assertEqual(coordinates(0, []), [])

    def test_invalid_tolerances_shape_and_dtype(self):
        for v in (-1, math.inf, math.nan, True, "0"):
            with self.subTest(v=v), self.assertRaises(ValueError):
                finite_tolerance(v)
        for a, e, atol in (
            (data([1], [1]), data([1], [1, 1]), 0),
            (data([1], dtype="int32"), data([1]), 0),
            (data([1], dtype="int32"), data([1], dtype="int32"), 1),
            (data([1]), data([1], dtype="int32"), 0),
        ):
            with self.assertRaises(ValueError):
                compare(a, e, atol, 0)

    def test_failure_preview_is_bounded_not_count(self):
        s, rows = compare(data(list(range(30))), data([-1] * 30), 0, 0)
        self.assertEqual(s["mismatches"], 30)
        self.assertEqual(len(s["first_mismatches"]), 20)
        self.assertEqual(len(rows), 30)


if __name__ == "__main__":
    unittest.main()
