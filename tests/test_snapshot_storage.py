"""Snapshot reuse is confined to each capture or portable report."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from tilelynx.analysis import manifest
from tilelynx.runtime.snapshot_storage import SnapshotStore, copy_capture
from tilelynx.runtime.unified_evidence import snapshots


class SnapshotStorageTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.capture = Path(temp.name) / "capture"
        self.copy = Path(temp.name) / "report/evidence/capture"
        self.folder = self.capture / "baseline/launches/0"
        self.folder.mkdir(parents=True)

    def test_reuse_between_workers_and_launches_preserves_logical_views(self):
        first = SnapshotStore()
        for phase in ("before", "after"):
            name = f"{phase}-0.bin"
            checksum = first.write(self.folder / name, b"abcd")
            item = dict(
                kind="tensor",
                file=name,
                bytes=4,
                sha256=checksum,
                dtype="int32",
                shape=[1],
                stride=[1],
                storage_offset=0,
                storage_bytes=4,
                alias_group=0,
            )
            (self.folder / f"{phase}.json").write_text(json.dumps([item]))
        original = self.folder / "before-0.bin"
        self.assertTrue(original.samefile(self.folder / "after-0.bin"))
        second = SnapshotStore()
        second.index_baseline(self.capture / "baseline")
        for launch in ("0", "1"):
            folder = self.capture / "instrumented/launches" / launch
            folder.mkdir(parents=True)
            checksum = second.write(folder / "before-0.bin", b"abcd")
            view = dict(item, file="before-0.bin", sha256=checksum, dtype="uint8", shape=[4])
            (folder / "before.json").write_text(json.dumps([view]))
            self.assertTrue(original.samefile(folder / "before-0.bin"))
            self.assertEqual(snapshots(folder, "before"), [view])
            second.write(folder / "after-0.bin", b"abce")
            self.assertFalse(original.samefile(folder / "after-0.bin"))
        self.assertEqual(snapshots(self.folder, "after"), [item])

    def test_report_compacts_legacy_snapshots_without_linking_source_or_other_files(self):
        for name in ("before-0.bin", "after-0.bin", "other.bin"):
            (self.folder / name).write_bytes(b"same")
        expected = manifest(self.capture)
        copy_capture(self.capture, self.copy, expected)
        copied = self.copy / self.folder.relative_to(self.capture)
        first = copied / "before-0.bin"
        self.assertTrue(first.samefile(copied / "after-0.bin"))
        self.assertFalse(first.samefile(copied / "other.bin"))
        self.assertFalse(first.samefile(self.folder / "before-0.bin"))
        (self.folder / "after-0.bin").write_bytes(b"changed")
        shutil.rmtree(self.capture)
        self.assertEqual(manifest(self.copy), expected)

    def test_fallback_preserves_contents_when_links_unavailable(self):
        store = SnapshotStore()
        with patch.object(os, "link", side_effect=OSError("unsupported")) as link:
            for phase in ("before", "after"):
                self.assertEqual(
                    store.write(self.folder / f"{phase}-0.bin", b"xyz"),
                    hashlib.sha256(b"xyz").hexdigest(),
                )
            copy_capture(self.capture, self.copy, manifest(self.capture))
            self.assertEqual(link.call_count, 2)
        self.assertEqual(manifest(self.capture), manifest(self.copy))
        for root in (self.capture, self.copy):
            folder = root / self.folder.relative_to(self.capture)
            self.assertFalse((folder / "before-0.bin").samefile(folder / "after-0.bin"))

    def test_existing_snapshot_cannot_be_truncated_through_an_alias(self):
        store = SnapshotStore()
        original = self.folder / "before-0.bin"
        alias = self.folder / "after-0.bin"
        store.write(original, b"one")
        store.write(alias, b"one")
        for raw in (b"one", b"two"):
            with self.assertRaises(FileExistsError):
                store.write(alias, raw)
        self.assertEqual(original.read_bytes(), b"one")
        self.assertEqual(alias.read_bytes(), b"one")
