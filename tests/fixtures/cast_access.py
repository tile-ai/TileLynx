"""Cast-wrapped reads with dtype changes, nesting and masked tails."""

import json
import os
from pathlib import Path

import torch
import tilelang
import tilelang.language as T


def build():
    @T.prim_func
    def main(
        x: T.Tensor((49,), "float16"),
        z: T.Tensor((49,), "float32"),
        y: T.Tensor((5, 64), "float32"),
    ):
        with T.Kernel(1, threads=32):
            tx = T.get_thread_binding()
            for k in T.serial(2):
                index = k * 32 + tx
                promoted = T.if_then_else(index < 49, T.Cast("float32", x[index]), 0.0)
                masked_cast = T.Cast("float32", T.if_then_else(index < 49, x[index], T.float16(0)))
                y[0, index] = promoted
                y[1, index] = masked_cast
                if index < 49:
                    identity = T.Cast("float32", z[index])
                    narrowed = T.Cast("float16", z[index])
                    nested = T.Cast("float32", T.Cast("float16", z[index]))
                    y[2, index] = identity
                    y[3, index] = narrowed
                    y[4, index] = nested
                else:
                    y[2, index] = 0.0
                    y[3, index] = 0.0
                    y[4, index] = 0.0

    return main


if __name__ == "__main__":
    z = (torch.arange(49, dtype=torch.float32, device="cuda") - 24) / 7
    x = z.half()
    y = tilelang.compile(build(), out_idx=[2], target="cuda")(x, z)
    expected = torch.zeros((5, 64), dtype=torch.float32, device="cuda")
    expected[0, :49] = expected[1, :49] = x.float()
    expected[2, :49] = z
    expected[3, :49] = expected[4, :49] = z.half().float()
    passed = torch.equal(y, expected)
    if os.environ.get("TLDBG_OUTPUT"):
        (Path(os.environ["TLDBG_OUTPUT"]) / "reference.json").write_text(
            json.dumps(dict(passed=passed))
        )
    assert passed
