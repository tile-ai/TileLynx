"""Isolate GPU input preparation from the process that later launches a test."""

import json
import os
from pathlib import Path
import sys
from inventory import attach, save
from manifest_workloads import prepare as materialize
from processes import run
from serialization import decode


def prepare(
    root, output, name, label, dtype_case, seed, *, generation_device="cpu", timeout=240, **kwargs
):
    if generation_device == "cpu":
        return materialize(root, output, name, label, dtype_case, seed, **kwargs)
    if generation_device != "cuda":
        raise ValueError("Input generation device must be cpu or cuda")
    request = dict(
        root=str(root),
        output=str(output),
        name=name,
        label=label,
        dtype_case=dtype_case,
        seed=seed,
        generation_device=generation_device,
        **kwargs,
    )
    path = output / "fixture-request.json"
    save(path, request)
    run(
        [sys.executable, str(Path(__file__).resolve()), str(path)],
        output,
        "fixture",
        dict(os.environ),
        timeout,
        Path(__file__).resolve().parents[2],
    )
    # The child has exited and released its CUDA context (required on an
    # exclusive-process GPU) before discovery or instrumented execution starts.
    return decode(json.loads((output / "case.json").read_text()))


if __name__ == "__main__":
    request = json.loads(Path(sys.argv[1]).read_text())
    root = attach(request.pop("root"))
    output = Path(request.pop("output"))
    materialize(root, output, **request)
