"""One CTA with known nonfinite inputs, FP16 overflow and a downstream NaN."""

import tilelang
import tilelang.language as T
import torch


@T.prim_func
def main(
    A: T.Tensor((32,), "float32"),
    F: T.Tensor((32,), "float32"),
    C: T.Tensor((32,), "float32"),
    D: T.Tensor((32,), "bfloat16"),
):
    with T.Kernel(1, threads=32):
        tx = T.get_thread_binding()
        x = A[tx]
        half = T.cast(x, "float16")
        bf = T.cast(x, "bfloat16")
        back = T.cast(half, "float32")
        value = back * F[tx]
        C[tx] = value
        D[tx] = bf


if __name__ == "__main__":
    kernel = tilelang.compile(main, out_idx=[2, 3], target="cuda")
    # Lanes 4, 5 and 6 start with nonfinite values. Lanes 1, 2 and 7
    # overflow in FP16. Only lane 7 multiplies the resulting infinity by zero.
    data = torch.tensor(
        [1.0003, 1e5, -1e5, 1e-10, float("nan"), float("inf"), -float("inf"), 1e5, 1.003]
        + [2.0] * 23,
        device="cuda",
        dtype=torch.float32,
    )
    factors = torch.ones_like(data)
    factors[7] = 0.0
    C, D = kernel(data, factors)
    torch.testing.assert_close(C, data.half().float() * factors, equal_nan=True, rtol=0, atol=0)
    torch.testing.assert_close(D, data.bfloat16(), equal_nan=True, rtol=0, atol=0)
