"""H200 GEMM for inspecting compiler-inferred shared and fragment layouts."""

import json
import os
from pathlib import Path

import torch
import tilelang
import tilelang.language as T


@T.prim_func
def main(
    a: T.Tensor((64, 32), "float16"),
    b: T.Tensor((32, 64), "float16"),
    c: T.Tensor((64, 64), "float32"),
):
    with T.Kernel(1, threads=128):
        a_shared = T.alloc_shared((64, 32), "float16")
        b_shared = T.alloc_shared((32, 64), "float16")
        accum = T.alloc_fragment((64, 64), "float32")
        T.copy(a, a_shared)
        T.copy(b, b_shared)
        T.clear(accum)
        T.gemm(a_shared, b_shared, accum)
        T.copy(accum, c)


if __name__ == "__main__":
    torch.manual_seed(42)
    a = torch.randn((64, 32), device="cuda", dtype=torch.float16)
    b = torch.randn((32, 64), device="cuda", dtype=torch.float16)
    actual = tilelang.compile(main, out_idx=[2], target="cuda")(a, b)
    expected = a.float() @ b.float()
    passed = torch.allclose(actual, expected, rtol=1e-3, atol=1e-3)
    if os.environ.get("TLDBG_OUTPUT"):
        (Path(os.environ["TLDBG_OUTPUT"]) / "reference.json").write_text(
            json.dumps(dict(passed=passed))
        )
    assert passed
