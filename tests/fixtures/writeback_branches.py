"""Compile-time branch choices nested inside a runtime thread guard."""

import json
import os
from pathlib import Path

import torch
import tilelang
import tilelang.language as T


def static_kernel(use_first):
    @T.prim_func
    def static_main(C: T.Tensor((1,), "int32")):
        with T.Kernel(3, threads=32) as _bx:
            tx = T.get_thread_binding()
            if tx == 0:
                if use_first:
                    T.atomic_add(C[0], 1)
                else:
                    T.atomic_add(C[0], 1)

    return static_main


def runtime_kernel():
    @T.prim_func
    def runtime_main(C: T.Tensor((1,), "int32")):
        with T.Kernel(3, threads=32) as bx:
            tx = T.get_thread_binding()
            if tx == 0:
                if bx < 2:
                    T.atomic_add(C[0], 1)
                else:
                    T.atomic_add(C[0], 1)

    return runtime_main


if __name__ == "__main__":
    for function in (static_kernel(True), static_kernel(False), runtime_kernel()):
        kernel = tilelang.compile(function, target="cuda")
        output = torch.zeros(1, dtype=torch.int32, device="cuda")
        kernel(output)
        assert output.item() == 3
    if os.environ.get("TLDBG_OUTPUT"):
        (Path(os.environ["TLDBG_OUTPUT"]) / "reference.json").write_text(
            json.dumps(dict(passed=True))
        )
