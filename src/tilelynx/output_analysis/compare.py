"""Scan logical tensor coordinates with optional sample-first comparison."""

import math

from ..numerics import coordinates, finite_tolerance, json_number, tensor_error
from ..sampling import stages
from .tensors import elements, shape_count
from .blocks import reductions


def scan(actual, expected, *, atol, rtol, emit, compare_mode="full"):
    atol, rtol = finite_tolerance(atol), finite_tolerance(rtol)
    integer = actual["dtype"].startswith(("int", "uint", "bool"))
    if expected is None and (atol or rtol):
        raise ValueError("tolerances require a reference")
    if expected is not None:
        if actual["shape"] != expected["shape"]:
            raise ValueError("reference shape must exactly match target (no broadcasting)")
        if integer and (expected["dtype"] != actual["dtype"] or atol or rtol):
            raise ValueError("integer/bool reference requires identical dtype and zero tolerances")
        if not integer and not expected["dtype"].startswith(("float", "bfloat")):
            raise ValueError("floating target requires floating reference")
    count, failures, max_abs, max_rel = shape_count(actual["shape"]), 0, None, None
    special = dict(nan=0, posinf=0, neginf=0)
    preview = []
    checked = 0

    def pending():
        nonlocal checked, max_abs, max_rel
        for plan in stages(actual["shape"], compare_mode):
            for matched, absolute, relative, indices in reductions(
                actual, expected, plan, atol, rtol, compare_mode != "full"
            ):
                checked += matched
                if absolute is not None:
                    max_abs = absolute if max_abs is None else max(max_abs, absolute)
                    max_rel = relative if max_rel is None else max(max_rel, relative)
                yield from elements(actual, indices)

    for index, a, bits in pending():
        checked += 1
        if math.isnan(a):
            special["nan"] += 1
        elif math.isinf(a):
            special["posinf" if a > 0 else "neginf"] += 1
        e, absolute, relative = None, None, None
        if expected is None:
            matched = math.isfinite(a)
            kind = "nan" if math.isnan(a) else "posinf" if a > 0 else "neginf"
        else:
            e = expected["values"][index]
            if integer:
                absolute = abs(int(a) - int(e))
                matched = a == e
                relative = absolute / abs(e) if e else (math.inf if absolute else 0.0)
                kind = "value_mismatch"
            else:
                matched, absolute, relative, kind = tensor_error(a, e, atol, rtol)
                if kind == "finite":
                    kind = "tolerance_exceeded"
            if absolute is not None:
                max_abs = absolute if max_abs is None else max(max_abs, absolute)
                max_rel = relative if max_rel is None else max(max_rel, relative)
        if not matched:
            failures += 1
            row = dict(
                index=index,
                coordinates=coordinates(index, actual["shape"]),
                actual=json_number(a),
                actual_bits=bits,
                expected=json_number(e),
                abs_error=json_number(absolute),
                relative_error=json_number(relative),
                reason=kind,
            )
            emit(row)
            if len(preview) < 100:
                preview.append(row)
            if compare_mode != "full":
                break
    if count == 0:
        outcome = "empty"
    elif checked < count and not failures:
        outcome = "sample_clean"
    elif expected is not None:
        outcome = "mismatch" if failures else "matched"
    else:
        outcome = "nonfinite_found" if failures else "no_nonfinite_found"
    return dict(
        mode="reference" if expected is not None else "nonfinite",
        outcome=outcome,
        compare_mode=compare_mode,
        checked_elements=checked,
        scan_complete=checked == count,
        elements=count,
        anomalies=failures,
        special_values=special,
        atol=atol,
        rtol=rtol,
        expected_dtype=expected["dtype"] if expected is not None else None,
        max_abs_error=json_number(max_abs),
        max_relative_error=json_number(max_rel),
        preview=preview,
    )
