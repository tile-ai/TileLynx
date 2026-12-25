"""Check two different output tensors from a single GPU launch."""

import sys

import tilelang
import tilelang.language as T
import torch

from tilelynx.numerics import check_output


@T.prim_func
def split(
    x: T.Tensor((32,), "float32"),
    values: T.Tensor((32,), "float32"),
    indices: T.Tensor((32,), "int32"),
):
    with T.Kernel(1, threads=32):
        tx = T.get_thread_binding()
        value = x[tx]
        values[tx] = value * 2.0
        indices[tx] = tx


if __name__ == "__main__":
    case = sys.argv[1]
    x = torch.arange(32, device="cuda", dtype=torch.float32)
    values, indices = tilelang.compile(split, out_idx=[1, 2], target="cuda")(x)
    check_output(values, x * 2 + int(case == "first"), atol=0, rtol=0)
    check_output(indices, x.int() + int(case == "last"), atol=0, rtol=0)
