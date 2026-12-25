"""Host numeric comparison; no TileLang or GPU imports at module load."""

import json
import math
import os
from pathlib import Path
from threading import Lock

from .protocols.dtypes import SNAPSHOT_WIDTH

INTEGERS = {name for name in SNAPSHOT_WIDTH if name == "bool" or name.startswith(("int", "uint"))}
FLOATS = {name for name in SNAPSHOT_WIDTH if name.startswith(("float", "bfloat"))}


def finite_tolerance(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("tolerance must be a finite, nonnegative number (not bool)")
    return float(value)


def json_number(value):
    if value is None or math.isfinite(value):
        return value
    return "NaN" if math.isnan(value) else ("+Inf" if value > 0 else "-Inf")


def finite_difference(a, b):
    """Absolute change for finite values, preserving integer precision."""
    # Mixed subtraction rounds large integers to binary64 before subtracting.
    if isinstance(a, int) and isinstance(b, float) and b.is_integer():
        return abs(a - int(b))
    if isinstance(b, int) and isinstance(a, float) and a.is_integer():
        return abs(int(a) - b)
    return abs(a - b)


def scalar_error(actual, expected, atol, rtol):
    if math.isnan(actual) or math.isnan(expected):
        return False, None, None, "nan"
    if math.isinf(actual) or math.isinf(expected):
        same = actual == expected
        return (
            same,
            0.0 if same else math.inf,
            0.0 if same else math.inf,
            "inf_equal" if same else "inf_mismatch",
        )
    error = finite_difference(actual, expected)
    limit = atol + rtol * abs(expected)
    if math.isinf(error):
        # Finite inputs can give an infinite difference and limit. Compare
        # the original values exactly and recover the finite relative error.
        from fractions import Fraction

        scale = abs(Fraction(expected))
        delta = abs(Fraction(actual) - Fraction(expected))
        matched = delta <= Fraction(atol) + Fraction(rtol) * scale
        return matched, error, float(delta / scale), "finite"
    relative = error / abs(expected) if expected else (0.0 if not error else math.inf)
    return error <= limit, error, relative, "finite"


# Tensor probes and block fallbacks use the same predicate as driver checks.
tensor_error = scalar_error


def _tensor_dtype(tensor):
    import torch

    if not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided or not tensor.numel():
        raise ValueError("expected a nonempty strided tensor")
    dtype = str(tensor.dtype).removeprefix("torch.")
    if dtype not in SNAPSHOT_WIDTH:
        raise ValueError(f"unsupported numeric dtype: {dtype}")
    return dtype


def tensor_data(tensor):
    """Materialize a full host tensor for callers that need every element."""
    import torch

    dtype = _tensor_dtype(tensor)
    if tensor.device.type != "cpu":
        raise ValueError("expected a CPU tensor")
    flat = tensor.detach().reshape(-1).clone(memory_format=torch.contiguous_format)
    width = flat.element_size()
    raw = flat.view(torch.uint8).numpy().tobytes()
    bits = [int.from_bytes(raw[i : i + width], "little") for i in range(0, len(raw), width)]
    # Widen only the values for comparison. Retain the original FP8 payload above.
    values = flat.float() if dtype.startswith("float8") else flat
    return dict(shape=list(tensor.shape), dtype=dtype, values=values.tolist(), bits=bits)


def coordinates(index, shape):
    result = []
    for extent in reversed(shape):
        index, coord = divmod(index, extent)
        result.append(coord)
    return list(reversed(result))


def compare(actual, expected, atol, rtol):
    """Compare immutable host data; retain raw bits separately from numeric values."""
    count = math.prod(actual["shape"])
    if count < 1 or any(
        len(data[key]) != count for data in (actual, expected) for key in ("values", "bits")
    ):
        raise ValueError("invalid or incomplete tensor data")
    block = (
        actual["values"],
        expected["values"],
        actual["bits"].__getitem__,
        expected["bits"].__getitem__,
    )
    return _compare(actual, expected, atol, rtol, [block], keep_rows=True)


def _compare(actual, expected, atol, rtol, blocks, *, keep_rows=False):
    atol, rtol = finite_tolerance(atol), finite_tolerance(rtol)
    if actual["shape"] != expected["shape"]:
        raise ValueError("reference shape must exactly match actual (no broadcasting)")
    integer = actual["dtype"] in INTEGERS
    if integer:
        if expected["dtype"] != actual["dtype"] or atol or rtol:
            raise ValueError("integer/bool requires identical dtype and zero tolerances")
    elif actual["dtype"] not in FLOATS or expected["dtype"] not in FLOATS:
        raise ValueError("floating actual requires a supported floating reference")
    count = math.prod(actual["shape"])
    rows, failures = [], []
    max_abs, max_rel = 0.0, 0.0
    specials = {side: {"nan": 0, "posinf": 0, "neginf": 0} for side in ("actual", "expected")}
    start = mismatches = 0
    for values, references, actual_bits, expected_bits in blocks:
        for offset, (a, e) in enumerate(zip(values, references, strict=True)):
            if integer:
                absolute = abs(int(a) - int(e))
                matched, relative, kind = (
                    a == e,
                    (absolute / abs(e) if e else (0.0 if not absolute else math.inf)),
                    "finite",
                )
            else:
                matched, absolute, relative, kind = scalar_error(a, e, atol, rtol)
            for side, number in (("actual", a), ("expected", e)):
                if math.isnan(number):
                    specials[side]["nan"] += 1
                elif math.isinf(number):
                    specials[side]["posinf" if number > 0 else "neginf"] += 1
            if absolute is not None:
                max_abs = max(max_abs, absolute)
                max_rel = max(max_rel, relative)
            if not matched:
                mismatches += 1
            if not keep_rows and (matched or len(failures) >= 20):
                continue
            i = start + offset
            row = dict(
                index=i,
                coordinates=coordinates(i, actual["shape"]),
                actual=json_number(a),
                expected=json_number(e),
                actual_bits=actual_bits(offset),
                expected_bits=expected_bits(offset),
                abs_error=json_number(absolute),
                relative_error=json_number(relative),
                matched=matched,
                kind=kind,
            )
            if keep_rows:
                rows.append(row)
            if not matched and len(failures) < 20:
                failures.append(row)
        start += len(values)
    if start != count:
        raise ValueError("incomplete tensor comparison")
    summary = dict(
        passed=mismatches == 0,
        shape=actual["shape"],
        actual_dtype=actual["dtype"],
        expected_dtype=expected["dtype"],
        atol=atol,
        rtol=rtol,
        elements=count,
        mismatches=mismatches,
        max_abs_error=json_number(max_abs),
        max_relative_error=json_number(max_rel),
        special_values=specials,
        first_mismatches=failures,
    )
    return summary, rows


# Each capture worker owns a separate output folder. Serialize checks from
# threads in the same driver across the entire read/modify/replace sequence.
_reference_lock = Lock()


def _aggregate_checks(checks):
    if not isinstance(checks, list) or not checks:
        raise ValueError("invalid output check list")
    for check in checks:
        if (
            not isinstance(check, dict)
            or type(check.get("passed")) is not bool
            or type(check.get("elements")) is not int
            or type(check.get("mismatches")) is not int
            or not 0 <= check["mismatches"] <= check["elements"]
            or check["passed"] != (check["mismatches"] == 0)
        ):
            raise ValueError("invalid output check result")
    failed = sum(not check["passed"] for check in checks)
    return dict(
        passed=failed == 0,
        check_count=len(checks),
        failed_checks=failed,
        elements=sum(c["elements"] for c in checks),
        mismatches=sum(c["mismatches"] for c in checks),
        checks=checks,
    )


def _save_reference(path, summary):
    with _reference_lock:
        result = summary  # Preserve the single-check format.
        if path.exists():
            previous = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(previous, dict):
                raise ValueError("invalid output reference")
            checks = previous.get("checks", [previous])
            if "checks" in previous and _aggregate_checks(checks) != previous:
                raise ValueError("inconsistent output check totals")
            result = _aggregate_checks([*checks, summary])
        temp = path.with_suffix(".json.tmp")
        temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temp.replace(path)


_CHECK_BLOCK = 8192


def _host_block(tensor, start, stop):
    import torch
    from .tensor_comparison import tensor_block

    flat = tensor_block(tensor, start, stop).cpu()

    # Extract the original bits only for preview rows, including FP8 NaN payloads.
    def bits(i):
        item = flat[i : i + 1].clone(memory_format=torch.contiguous_format)
        return int.from_bytes(item.view(torch.uint8).numpy().tobytes(), "little")

    values = flat.float() if str(flat.dtype).startswith("torch.float8") else flat
    return values.tolist(), bits


def _blocks(actual, expected):
    for start in range(0, actual.numel(), _CHECK_BLOCK):
        stop = min(start + _CHECK_BLOCK, actual.numel())
        values, actual_bits = _host_block(actual, start, stop)
        references, expected_bits = _host_block(expected, start, stop)
        yield values, references, actual_bits, expected_bits


def check_output(actual, expected, *, atol, rtol):
    """Return this check's summary. In capture mode any failed check fails the worker's numerical verdict."""
    a = dict(dtype=_tensor_dtype(actual), shape=list(actual.shape))
    e = dict(dtype=_tensor_dtype(expected), shape=list(expected.shape))
    summary, _ = _compare(a, e, atol, rtol, _blocks(actual.detach(), expected.detach()))
    folder = os.environ.get("TLDBG_OUTPUT")
    if folder:
        _save_reference(Path(folder) / "reference.json", summary)
    elif not summary["passed"]:
        raise AssertionError(f"output reference mismatch: {summary['mismatches']} elements")
    return summary
