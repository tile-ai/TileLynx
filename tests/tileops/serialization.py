"""Lossless standard-JSON encoding for nonfinite manifest parameter bounds."""

import math

TAG = "__tilelynx_float__"


def encode(value):
    if isinstance(value, float) and not math.isfinite(value):
        return {TAG: "nan" if math.isnan(value) else "inf" if value > 0 else "-inf"}
    if isinstance(value, dict):
        if TAG in value:
            raise ValueError("Manifest uses a reserved fixture encoding key")
        return {k: encode(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [encode(v) for v in value]
    return value


def decode(value):
    if isinstance(value, dict):
        if set(value) == {TAG}:
            if value[TAG] not in ("nan", "inf", "-inf"):
                raise ValueError("Invalid nonfinite fixture value")
            return float(value[TAG])
        return {k: decode(v) for k, v in value.items()}
    if isinstance(value, list):
        return [decode(v) for v in value]
    return value
