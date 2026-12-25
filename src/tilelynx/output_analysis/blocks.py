"""Optional bounded NumPy reductions for logical snapshots.

Only unambiguous matches contribute to the vector reduction. The scalar reader
handles every other position, including nonfinite values and overflow.
"""

from bisect import bisect_left

from ..sampling import ScanRange


def _numpy():
    try:
        import numpy
    except ImportError:
        return None
    return numpy


def _view(np, actual, start, stop):
    dtype = actual["dtype"]
    if dtype == "bfloat16":
        words = np.frombuffer(actual["raw"], "<u2", stop - start, 2 * start)
        return (words.astype("<u4") << 16).view("<f4")
    fmt = np.dtype(dtype).newbyteorder("<")
    return np.frombuffer(actual["raw"], fmt, stop - start, start * fmt.itemsize)


def _reduce(np, values, reference, atol, rtol, skipped, early):
    absolute = relative = None
    if reference is None:
        review = ~np.isfinite(values)
    elif values.dtype.kind != "f":
        # Never subtract fixed-width integers. Mismatch details use Python ints.
        review = values != np.asarray(reference, dtype=values.dtype)
        absolute, relative = 0, 0.0
    else:
        with np.errstate(all="ignore"):
            # Widening a signaling NaN can itself raise under strict NumPy settings.
            # Leave the source bytes intact for the scalar diagnostic.
            a = values.astype(np.float64, copy=False)
            e = np.asarray(reference, dtype=np.float64)
            delta = np.abs(a - e)
            magnitude = np.abs(e)
            limit = atol + rtol * magnitude
            # A JSON integer or its difference can round to 2**53 in binary64.
            # Recheck those positions against the original Python numbers.
            review = (
                ~np.isfinite(delta)
                | ~np.isfinite(limit)
                | (delta > limit)
                | (magnitude >= 2**53)
                | (delta >= 2**53)
            )
    if skipped:
        review[list(skipped)] = False
    positions = np.flatnonzero(review)
    # A stop at the first anomaly must never include statistics from later rows.
    if early and positions.size:
        end = int(positions[0])
        left = bisect_left(skipped, end)
        matched = end - left
        # An overflow or matching infinity may need review without failing.
        # Resume the scalar scan there so only the inspected prefix contributes.
        tail = ScanRange(len(values) - end, tuple(i - end for i in skipped[left:]))
        candidates = (end + i for i in tail)
    else:
        end = len(values)
        matched = end - len(skipped) - len(positions)
        candidates = positions
    if not matched:
        absolute = relative = None
    elif reference is not None and values.dtype.kind == "f":
        delta[positions] = 0
        if skipped:
            delta[list(skipped)] = 0
        delta, magnitude = delta[:end], magnitude[:end]
        absolute = float(delta.max())
        with np.errstate(all="ignore"):
            np.divide(delta, magnitude, out=delta, where=delta != 0)
        relative = float(delta.max())
    return matched, absolute, relative, candidates


def reductions(actual, expected, plan, atol, rtol, early):
    """Yield matched count, maxima and ordered indices requiring scalar checks."""
    if (
        not isinstance(plan, ScanRange)
        or plan.count < 32768
        or actual["dtype"].startswith("float8")
    ):
        yield 0, None, None, plan
        return
    np = _numpy()
    if np is None:
        yield 0, None, None, plan
        return
    for start, stop, skipped in plan.blocks():
        values = _view(np, actual, start, stop)
        reference = expected["values"][start:stop] if expected is not None else None
        matched, absolute, relative, positions = _reduce(
            np, values, reference, atol, rtol, skipped, early
        )
        yield matched, absolute, relative, (start + int(i) for i in positions)
