"""Two launches. The second copies a single NaN from the last tile row."""

import tilelang
import tilelang.language as T
import torch


@T.prim_func
def main(A: T.Tensor((4096, 4096), "float32"), C: T.Tensor((4096, 4096), "float32")):
    with T.Kernel(256, 256, threads=128) as (bx, by):
        tile = T.alloc_fragment((16, 16), "float32")
        T.copy(A[by * 16, bx * 16], tile)
        T.copy(tile, C[by * 16, bx * 16])


if __name__ == "__main__":
    kernel = tilelang.compile(main, out_idx=[-1], target="cuda")
    data = torch.ones((4096, 4096), device="cuda", dtype=torch.float32)
    with torch.cuda.stream(torch.cuda.Stream()):
        torch.cuda.synchronize()
        first = kernel(data)
        data[4095, 2051] = float("nan")
        second = kernel(data)
        assert first[4095, 2051].item() == 1 and torch.isnan(second[4095, 2051]).item()
