"""Repeated-run evidence must distinguish byte equality from numerical agreement."""

import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).parent / "tileops"))
from repeatability import compare


@unittest.skipUnless(importlib.util.find_spec("torch"), "comparison requires Torch")
class RepeatabilityTests(unittest.TestCase):
    def test_route_oracle_accepts_reordering_but_rejects_broken_association(self):
        import torch
        from scenarios.indexed_route_stats import validate

        ids = torch.tensor([[0], [0]], dtype=torch.int32)
        initial = torch.full((8,), 99, dtype=torch.int32)
        first = torch.tensor([2, 0, 0, 1, 0, 1, 99, 99], dtype=torch.int32)
        second = torch.tensor([2, 0, 1, 0, 1, 0, 99, 99], dtype=torch.int32)
        self.assertTrue(validate(ids, first, initial, 2))
        self.assertTrue(validate(ids, second, initial, 2))
        for slot, wrong in ((0, 1), (2, 9), (4, 0), (7, 0)):
            broken = second.clone()
            broken[slot] = wrong
            self.assertFalse(validate(ids, broken, initial, 2))

    def pair(self, root, dtype, fmt, left, right):
        folders = [Path(root) / str(i) for i in range(2)]
        for folder, values in zip(folders, (left, right)):
            (folder / "output").mkdir(parents=True)
            raw = struct.pack("<" + fmt * len(values), *values)
            (folder / "output/values-0.bin").write_bytes(raw)
            item = dict(
                kind="tensor",
                dtype=dtype,
                shape=[len(values)],
                file="values-0.bin",
                sha256=hashlib.sha256(raw).hexdigest(),
            )
            (folder / "execution.json").write_text(
                json.dumps(dict(compiles=[], launches=[], snapshots={"output": [item]}))
            )
            (folder / "reference.json").write_text('{"passed": true}')
        return folders

    def test_integer_permutation_is_not_byte_equality(self):
        with tempfile.TemporaryDirectory() as root:
            result = compare(*self.pair(root, "int32", "i", [1, 3, 2], [2, 3, 1]))["comparisons"][0]
            self.assertFalse(result["bitwise_equal"])
            self.assertTrue(result["sorted_equal"])
            self.assertEqual(result["different_elements"], 2)

    def test_signed_zero_and_nan_are_reported_separately_from_bytes(self):
        with tempfile.TemporaryDirectory() as root:
            result = compare(
                *self.pair(
                    root, "float32", "f", [0.0, float("nan"), 1.0], [-0.0, float("nan"), 1.125]
                )
            )["comparisons"][0]
            self.assertFalse(result["bitwise_equal"])
            self.assertEqual(result["different_elements"], 1)
            self.assertEqual(result["max_abs_finite"], 0.125)

    def test_changed_program_cannot_be_called_baseline_repeatability(self):
        with tempfile.TemporaryDirectory() as root:
            folders = self.pair(root, "int32", "i", [1], [1])
            path = folders[1] / "execution.json"
            record = json.loads(path.read_text())
            record["compiles"] = [{"cuda_sha256": "changed"}]
            path.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "Compiled CUDA"):
                compare(*folders)

    def test_optional_output_structure_is_not_silently_discarded(self):
        with tempfile.TemporaryDirectory() as root:
            folders = self.pair(root, "int32", "i", [1], [1])
            for folder, kind in zip(folders, ("none", "value")):
                path = folder / "execution.json"
                record = json.loads(path.read_text())
                record["output_structure"] = {"kind": kind}
                path.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "Output structures"):
                compare(*folders)


if __name__ == "__main__":
    unittest.main()
