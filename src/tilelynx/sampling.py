"""Deterministic logical index order shared by offline tensor comparisons."""

import math
import random
from bisect import bisect_left
from dataclasses import dataclass


MODES = ("full", "fail-fast", "sample")
SAMPLE_LIMIT = 4096
BLOCK_SIZE = 65536


@dataclass(frozen=True)
class ScanRange:
    """Sequential logical positions with already checked probes omitted."""

    count: int
    skipped: tuple = ()

    def __iter__(self):
        start = 0
        for index in self.skipped:
            yield from range(start, index)
            start = index + 1
        yield from range(start, self.count)

    def blocks(self, size=BLOCK_SIZE):
        left = 0
        for start in range(0, self.count, size):
            stop = min(start + size, self.count)
            right = bisect_left(self.skipped, stop, left)
            if right - left < stop - start:
                yield start, stop, tuple(i - start for i in self.skipped[left:right])
            left = right


def analysis_match(complete, launches):
    """A clean subset is inconclusive. Any proven difference takes priority."""
    if not complete or any(
        launch["arguments_outputs_matched"] is False
        or any(not p["matched"] for p in launch["comparisons"])
        for launch in launches
    ):
        return False
    if any(launch["arguments_outputs_matched"] is None for launch in launches):
        return None
    return True


def stages(shape, mode):
    """Yield disjoint batches. Only the bounded probes need index storage."""
    if mode not in MODES:
        raise ValueError(f"unknown comparison mode: {mode}")
    count = math.prod(shape)
    if mode == "full" or not count:
        yield ScanRange(count)
        return

    # Include the corners and center of the last two axes, even for batched data.
    cols = shape[-1] if shape else 1
    rows = shape[-2] if len(shape) > 1 else 1
    center = (count // (rows * cols) // 2 * rows + rows // 2) * cols + cols // 2
    anchors = (
        0,
        count - 1,
        center,
        cols - 1,
        (rows - 1) * cols,
        count - cols,
        count - rows * cols,
        rows * cols - 1,
    )
    seen = set()
    rng = random.Random(0)
    for limit in (256, SAMPLE_LIMIT):
        goal = min(limit, count)
        batch = []
        if not seen:
            batch.extend(dict.fromkeys(anchors))
            seen.update(batch)
        # Jitter within equal strata to avoid sampling the same column in every row.
        slots = goal - len(seen)
        for i in range(slots):
            index = rng.randrange(i * count // slots, (i + 1) * count // slots)
            if index not in seen:
                batch.append(index)
                seen.add(index)
        if len(seen) < goal:
            for index in range(count):
                if index not in seen:
                    batch.append(index)
                    seen.add(index)
                    if len(seen) == goal:
                        break
        yield batch
        if len(seen) == count:
            return
    if mode == "fail-fast":
        yield ScanRange(count, tuple(sorted(seen)))
