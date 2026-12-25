"""Runtime shape constraints and raw FP8 storage, without a GPU dependency."""

from pathlib import Path
import tempfile
import unittest
from tilelynx.runtime.parameters import bind
from tilelynx.runtime.tensor_views import restore_storage
from tilelynx.protocols.dtypes import UNIFIED_WIDTH


def var(name):
    return dict(var=name, dtype="int32")


def binary(op, a, b):
    return dict(op=op, dtype="int32", args=[a, b])


def binding(dimensions, actual):
    parameters = [dict(kind="tensor", dtype="float32", shape=[d], strides=[]) for d in dimensions]
    items = [dict(kind="tensor", dtype="float32", shape=[n], stride=[1]) for n in actual]
    return bind(parameters, items, list(range(len(items))))


class SnapshotBindings(unittest.TestCase):
    def test_fp8_alias_binding_preserves_metadata_and_rejects_other_encodings(self):
        parameters = [dict(kind="tensor", dtype="float8_e4m3", shape=[4], strides=[])]
        item = dict(kind="tensor", dtype="float8_e4m3fn", shape=[4], stride=[1])
        self.assertEqual(bind(parameters, [item], [0]), {})
        self.assertEqual(parameters[0]["dtype"], "float8_e4m3")
        self.assertEqual(item["dtype"], "float8_e4m3fn")
        for dtype in ("float8_e5m2", "float8_e4m3fnuz", "uint8"):
            with self.assertRaisesRegex(ValueError, "differs"):
                bind(parameters, [dict(item, dtype=dtype)], [0])

    def test_inverts_affine_shapes_and_propagates_constraints(self):
        self.assertEqual(binding([binary("Add", var("n"), 1)], [17]), {"n": 16})
        self.assertEqual(
            binding([binary("Add", var("n"), var("m")), binary("Mul", var("m"), 2)], [9, 8]),
            {"m": 4, "n": 5},
        )
        self.assertEqual(binding([binary("Sub", 19, binary("Mul", var("n"), 3))], [4]), {"n": 5})

    def test_rejects_ambiguous_nonlinear_and_inconsistent_constraints(self):
        for expr in (
            binary("FloorDiv", var("n"), 2),
            binary("Mul", var("n"), var("n")),
            binary("Mul", 0, var("n")),
            binary("Add", dict(var="n", dtype="uint32"), 1),
        ):
            with self.assertRaises(KeyError):
                binding([expr], [8])
        with self.assertRaisesRegex(ValueError, "nonintegral"):
            binding([binary("Mul", var("n"), 2)], [9])
        with self.assertRaisesRegex(ValueError, "differs"):
            binding([var("n"), binary("Add", var("n"), 1)], [8, 10])

    def test_fp8_snapshots_preserve_bytes_without_enabling_print_decode(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            raw = bytes([0, 128, 127, 255])
            (folder / "fp8.bin").write_bytes(raw)
            item = dict(
                kind="tensor",
                dtype="float8_e4m3fn",
                shape=[2, 2],
                stride=[2, 1],
                storage_offset=0,
                alias_group=0,
                storage_bytes=4,
                file="fp8.bin",
            )
            self.assertEqual(restore_storage([item], folder)[0], raw)
            self.assertNotIn("float8_e4m3fnuz", UNIFIED_WIDTH)


if __name__ == "__main__":
    unittest.main()
