"""Logical snapshot bytes mapped onto the original strided storage."""

import itertools
import math

from ..protocols.dtypes import SNAPSHOT_WIDTH


def element_bytes(item):
    return max(1, SNAPSHOT_WIDTH[item["dtype"]] // 8)


def _contiguous_suffix(shape, stride):
    block, rank = 1, len(shape)
    while rank and (shape[rank - 1] == 1 or stride[rank - 1] == block):
        rank -= 1
        block *= shape[rank]
    return rank, block


def byte_spans(shape, stride, offset, width):
    if not math.prod(shape):
        return
    rank, block = _contiguous_suffix(shape, stride)
    for coordinates in itertools.product(*(range(n) for n in shape[:rank])):
        start = (offset + sum(i * s for i, s in zip(coordinates, stride))) * width
        yield start, block * width


def storage_end(shape, stride, offset, width):
    return (
        offset + (1 + sum((n - 1) * s for n, s in zip(shape, stride)) if math.prod(shape) else 0)
    ) * width


def _contiguous(item):
    rank, _ = _contiguous_suffix(item["shape"], item["stride"])
    return rank == 0


def _compare_region(left, offset, right, length):
    with left.open("rb") as a, right.open("rb") as b:
        a.seek(offset)
        while length:
            size = min(length, 1024 * 1024)
            chunk = a.read(size)
            if len(chunk) != size or chunk != b.read(size):
                raise ValueError("overlapping tensor snapshots contain inconsistent bytes")
            length -= size


def verify_overlaps(items, folder):
    """Check one alias group after validating each file's size, hash and bounds."""
    views = [item for item in items if item["bytes"]]
    if not all(_contiguous(item) for item in views):
        # Even a lone strided view can alias itself, e.g. a broadcast dimension.
        restore_storage(views, folder)
        return
    if len(views) < 2:
        return

    def start(item):
        return item["storage_offset"] * element_bytes(item)

    # In start order, the previous interval reaching farthest right covers
    # the entire previously seen portion of the next interval, even after
    # nested views. Compare that overlap once, in bytes across dtype changes.
    ordered = sorted(views, key=start)
    previous = folder / ordered[0]["file"]
    base = start(ordered[0])
    end = base + ordered[0]["bytes"]
    for item in ordered[1:]:
        begin = start(item)
        stop = begin + item["bytes"]
        path = folder / item["file"]
        if begin < end:
            _compare_region(previous, begin - base, path, min(stop, end) - begin)
        if stop > end:
            previous, base, end = path, begin, stop


def restore_storage(items, folder):
    """Validate overlapping bytes and return shared bytearrays per alias group."""
    groups, masks = {}, {}
    for item in items:
        if item["kind"] != "tensor":
            continue
        group, size = item["alias_group"], item["storage_bytes"]
        if group not in groups:
            groups[group], masks[group] = bytearray(size), bytearray(size)
        target, mask = groups[group], masks[group]
        raw = (folder / item["file"]).read_bytes()
        cursor = 0
        for start, length in byte_spans(
            item["shape"], item["stride"], item["storage_offset"], element_bytes(item)
        ):
            chunk = raw[cursor : cursor + length]
            if any(mask[start : start + length]):
                if any(
                    flag and old != new
                    for flag, old, new in zip(
                        mask[start : start + length], target[start : start + length], chunk
                    )
                ):
                    raise ValueError("overlapping tensor snapshots contain inconsistent bytes")
            target[start : start + length] = chunk
            mask[start : start + length] = b"\1" * length
            cursor += length
        if cursor != len(raw):
            raise ValueError("logical snapshot size differs from view")
    return groups
