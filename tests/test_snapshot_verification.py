"""Offline alias checks must agree with full storage reconstruction."""

import hashlib
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

from tilelynx.runtime import tensor_views
from tilelynx.runtime.unified_evidence import snapshots


class SnapshotVerificationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.items = []

    def view(self, raw, offset=0, *, shape=None, stride=None, dtype="uint8", group=0, size=64):
        filename = f"after-{len(self.items)}.bin"
        (self.folder / filename).write_bytes(raw)
        item = dict(
            kind="tensor",
            dtype=dtype,
            shape=[len(raw)] if shape is None else shape,
            stride=[1] if stride is None else stride,
            storage_offset=offset,
            alias_group=group,
            storage_bytes=size,
            file=filename,
            bytes=len(raw),
            sha256=hashlib.sha256(raw).hexdigest(),
        )
        self.items.append(item)
        return item

    def verify(self):
        (self.folder / "after.json").write_text(json.dumps(self.items), encoding="utf-8")
        self.assertEqual(snapshots(self.folder, "after"), self.items)

    def test_contiguous_skips_reconstruction_and_disjoint_reads(self):
        self.view(b"abc", 12, shape=[1, 3, 1], stride=[0, 1, 77])
        self.view(b"", 64, shape=[0, 3], stride=[0, 0])
        self.view(b"x", 11, shape=[], stride=[], dtype="bool")
        self.items.append(dict(kind="scalar", dtype="int", value=3))
        self.view(b"y", 12, group=1, dtype="float8_e4m3fn")
        with (
            patch.object(tensor_views, "restore_storage", side_effect=AssertionError),
            patch.object(tensor_views, "_compare_region", side_effect=AssertionError),
        ):
            self.verify()

    def test_nested_then_extending_views_use_byte_offsets(self):
        # Sorted byte ranges [2,10), [3,4), [6,12), [10,13).
        self.view(b"klm", 10)
        self.view(b"d", 3)
        self.view(b"cdefghij", 1, dtype="float16", shape=[4])
        self.view(b"ghijkl", 3, dtype="int16", shape=[3])
        with patch.object(tensor_views, "restore_storage", side_effect=AssertionError):
            self.verify()
            self.view(b"Z", 8)
            with self.assertRaisesRegex(ValueError, "inconsistent bytes"):
                self.verify()

    def test_chunk_boundary_and_corrupt_hash(self):
        raw = b"x" * (1024 * 1024 + 7)
        self.view(raw, size=len(raw))
        other = self.view(raw, size=len(raw))
        self.verify()
        changed = raw[:-1] + b"y"
        (self.folder / other["file"]).write_bytes(changed)
        with self.assertRaisesRegex(ValueError, "snapshot bytes differ"):
            self.verify()
        other["sha256"] = hashlib.sha256(changed).hexdigest()
        with self.assertRaisesRegex(ValueError, "inconsistent bytes"):
            self.verify()

    def test_strided_view_can_overlap_itself_or_contiguous_peer(self):
        self.view(b"aa", 2, stride=[0])
        self.view(b"abc", 2)
        self.verify()
        self.view(b"ax", 2, stride=[2])
        with self.assertRaisesRegex(ValueError, "inconsistent bytes"):
            self.verify()
        self.items.clear()
        self.view(b"ab", 3, stride=[0])
        with self.assertRaisesRegex(ValueError, "inconsistent bytes"):
            self.verify()

    def test_singleton_still_checks_metadata_length_and_hash(self):
        for change in (
            dict(storage_offset=63),
            dict(alias_group=1),
            dict(shape=[1]),
            dict(bytes=1),
            dict(sha256="bad"),
            dict(stride=[-1]),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.items.clear()
                self.view(b"ab").update(change)
                self.verify()
        self.items.clear()
        item = self.view(b"ab")
        (self.folder / item["file"]).write_bytes(b"a")
        item["sha256"] = hashlib.sha256(b"a").hexdigest()
        with self.assertRaisesRegex(ValueError, "snapshot bytes differ"):
            self.verify()

    def test_random_intervals_agree_with_storage_reconstruction(self):
        rng = random.Random(123)
        outcomes = set()
        for case in range(100):
            self.items.clear()
            storage = rng.randbytes(64)
            for _ in range(rng.randrange(1, 9)):
                offset = rng.randrange(32)
                raw = bytearray(storage[offset : offset + rng.randrange(33)])
                if raw and rng.random() < 0.3:
                    raw[rng.randrange(len(raw))] ^= 1
                self.view(raw, offset)
            with self.subTest(case=case):
                try:
                    tensor_views.restore_storage(self.items, self.folder)
                except ValueError as exc:
                    self.assertIn("inconsistent bytes", str(exc))
                    outcomes.add("conflict")
                    with self.assertRaisesRegex(ValueError, "inconsistent bytes"):
                        self.verify()
                else:
                    outcomes.add("consistent")
                    self.verify()
        self.assertEqual(outcomes, {"conflict", "consistent"})
