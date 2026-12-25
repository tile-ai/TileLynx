import json
import math
import struct
import unittest

from tilelynx.output_analysis.compare import scan
from tilelynx.output_analysis.tensors import reference


def tensor(values, shape=None, dtype="float32"):
    formats = {
        "float16": "e",
        "float32": "f",
        "float64": "d",
        "int64": "q",
        "uint64": "Q",
        "bool": "?",
    }
    return dict(
        shape=shape if shape is not None else [len(values)],
        dtype=dtype,
        raw=b"".join(struct.pack("<" + formats[dtype], value) for value in values),
    )


def compare(actual, expected=None, **kwargs):
    rows = []
    result = scan(
        actual, expected, atol=kwargs.get("atol", 0), rtol=kwargs.get("rtol", 0), emit=rows.append
    )
    return result, rows


class OutputLocationTests(unittest.TestCase):
    def test_nonfinite_coordinates_and_bits(self):
        summary, rows = compare(tensor([0, math.nan, math.inf, -math.inf, 5, 6], [2, 3]))
        self.assertEqual(summary["outcome"], "nonfinite_found")
        self.assertEqual([r["coordinates"] for r in rows], [[0, 1], [0, 2], [1, 0]])
        self.assertEqual([r["reason"] for r in rows], ["nan", "posinf", "neginf"])
        self.assertEqual(rows[1]["actual_bits"], "0x7f800000")
        self.assertIsNone(rows[0]["expected"])

    def test_reference_tolerance_and_special_values(self):
        actual = tensor([1.125, 1.25, math.nan, math.inf, -math.inf], dtype="float64")
        expected = reference(
            json.dumps(dict(shape=[5], dtype="float64", values=[1, 1, "NaN", "+Inf", "+Inf"]))
        )
        summary, rows = compare(actual, expected, atol=0.125)
        self.assertEqual([r["index"] for r in rows], [1, 2, 4])
        self.assertEqual(summary["outcome"], "mismatch")
        self.assertEqual(rows[0]["abs_error"], 0.25)
        self.assertIsNone(rows[1]["abs_error"])

    def test_float64_overflow_does_not_match_inf_to_inf_threshold(self):
        expected = dict(shape=[1], dtype="float64", values=[-1.7e308])
        result, rows = compare(tensor([1.7e308], dtype="float64"), expected, rtol=1.5)
        self.assertEqual(result["anomalies"], 1)
        self.assertEqual(rows[0]["abs_error"], "+Inf")
        self.assertEqual(rows[0]["relative_error"], 2.0)

    def test_preview_cap_does_not_drop_errors(self):
        summary, rows = compare(tensor([math.nan] * 105))
        self.assertEqual(
            (summary["anomalies"], len(rows), len(summary["preview"])), (105, 105, 100)
        )
