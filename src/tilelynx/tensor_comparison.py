"""Bounded CPU tensor comparison for schema 3 Python references."""

from bisect import bisect_left

from .numerics import coordinates, json_number, tensor_error
from .sampling import BLOCK_SIZE


def tensor_block(tensor, start, stop):
    import torch

    if tensor.is_contiguous():
        return tensor.view(-1)[start:stop]
    # Flattening a transposed view would allocate a full contiguous copy.
    indices = torch.arange(start, stop, device=tensor.device)
    if str(tensor.dtype).startswith(("torch.float8", "torch.uint")):
        # CPU take lacks kernels for FP8 and the wider unsigned types.
        signed = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
        return torch.take(tensor.view(signed[tensor.element_size()]), indices).view(tensor.dtype)
    return torch.take(tensor, indices)


def _first_difference(a, e, atol, rtol):
    """Return the first mismatch offset in a block, or None when it matches."""
    import torch

    if not a.is_floating_point():
        bad = a != e
    else:
        # Python uses binary64 even when the snapshot has a narrower dtype.
        a, e = a.double(), e.double()
        delta = (a - e).abs()
        limit = atol + rtol * e.abs()
        bad = ~((a == e) | (delta.isfinite() & (delta <= limit)))
    if not bad.any():
        return None
    # Index the positions lazily. Iterating a Torch tensor directly unbinds all
    # rows, which can allocate thousands of tensors for a dense mismatch.
    positions = bad.nonzero().flatten()
    for index in range(positions.numel()):
        offset = positions[index].item()
        # An infinite difference and threshold can arise from finite operands.
        if (
            a.is_floating_point()
            and torch.isinf(limit[offset])
            and tensor_error(a[offset].item(), e[offset].item(), atol, rtol)[0]
        ):
            continue
        return offset
    return None


def compare_range(actual, expected, atol, rtol, plan):
    """Return the logical prefix length and error. Previously probed values match."""
    import torch

    checked = 0
    # Keep tiny elementwise operations below the parallel dispatch threshold
    # on large CPU pools. Never change application-wide Torch thread settings.
    size = BLOCK_SIZE if torch.get_num_threads() <= 8 else 16384
    with torch.no_grad():
        for start, stop, skipped in plan.blocks(size):
            a = tensor_block(actual, start, stop)
            e = tensor_block(expected, start, stop)
            offset = _first_difference(a, e, atol, rtol)
            if offset is not None:
                checked += offset + 1 - bisect_left(skipped, offset)
                return checked, dict(
                    coordinates=coordinates(start + offset, actual.shape),
                    actual=json_number(a[offset].item()),
                    expected=json_number(e[offset].item()),
                )
            checked += stop - start - len(skipped)
    return checked, None
