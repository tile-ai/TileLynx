"""Keep logical snapshot paths while sharing immutable bytes within one artifact."""

import json
import os
from pathlib import Path
import re
import shutil

from ..instrument import digest


class SnapshotStore:
    """One index per capture or report. Never link back to an external artifact."""

    def __init__(self):
        self._files = {}

    def index_baseline(self, baseline):
        """The instrumented worker starts in a fresh process after baseline exits."""
        for folder in (baseline / "launches").iterdir():
            if not folder.name.isdecimal() or folder.is_symlink():
                continue
            for phase in ("before", "after"):
                items = json.loads((folder / f"{phase}.json").read_text(encoding="utf-8"))
                for slot, item in enumerate(items):
                    if item["kind"] == "tensor":
                        path = folder / f"{phase}-{slot}.bin"
                        if path.resolve() == path.absolute():
                            self._files.setdefault((item["sha256"], item["bytes"]), path)

    def _link(self, key, destination):
        existing = self._files.get(key)
        if existing is None:
            return False
        try:
            os.link(existing, destination)
        except FileExistsError:
            raise
        except OSError:
            # Filesystems without hard links, cross-device paths and link limits.
            return False
        return True

    def write(self, path, raw):
        checksum = digest(raw)
        key = checksum, len(raw)
        if not self._link(key, path):
            # Never truncate an existing name: it may share another snapshot's inode.
            with path.open("xb") as stream:
                stream.write(raw)
            self._files[key] = path
        return checksum

    def copy(self, source, destination, checksum):
        key = checksum, source.stat().st_size
        if not self._link(key, destination):
            shutil.copy2(source, destination)
            self._files[key] = destination


_SNAPSHOT = re.compile(r"(baseline|instrumented)/launches/[0-9]+/(before|after)-[0-9]+\.bin")


def copy_capture(source, destination, hashes):
    """Copy the first occurrence into the report, including for legacy captures."""
    store = SnapshotStore()

    def copy_file(src, dst):
        name = Path(src).relative_to(source).as_posix()
        if _SNAPSHOT.fullmatch(name) and name in hashes:
            store.copy(Path(src), Path(dst), hashes[name])
        else:
            shutil.copy2(src, dst)
        return dst

    shutil.copytree(source, destination, copy_function=copy_file)
