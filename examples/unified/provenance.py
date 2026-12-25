"""Repeated writes with real consumers; choose ordinary copy, TMA or fragment."""

import argparse
import json
import os
from pathlib import Path

import torch
import tilelang
import tilelang.language as T


def build(kind):
    @T.prim_func
    def main(
        a: T.Tensor((8, 16), "float32"),
        b: T.Tensor((8, 16), "float32"),
        c: T.Tensor((8, 16), "float32"),
        d: T.Tensor((8, 16), "float32"),
    ):
        with T.Kernel(1, threads=128):
            x = (
                T.alloc_fragment((8, 16), "float32")
                if kind == "fragment"
                else T.alloc_shared((8, 16), "float32")
            )
            T.copy(a, x, prefer_instruction="tma" if kind == "tma" else "sync")
            for i, j in T.Parallel(8, 16):
                c[i, j] = x[i, j] * 2 + 1
            T.sync_threads()
            T.copy(b, x, prefer_instruction="tma" if kind == "tma" else "sync")
            for i, j in T.Parallel(8, 16):
                d[i, j] = x[i, j] * 3 - 2
            T.sync_threads()

    return main


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=("shared", "tma", "fragment"), default="shared")
    args = parser.parse_args()
    a = torch.arange(128, device="cuda", dtype=torch.float32).reshape(8, 16) / 4
    b = -a - 3
    c, d = tilelang.compile(build(args.kind), out_idx=[2, 3], target="cuda")(a, b)
    passed = torch.equal(c, a * 2 + 1) and torch.equal(d, b * 3 - 2)
    if os.environ.get("TLDBG_OUTPUT"):
        (Path(os.environ["TLDBG_OUTPUT"]) / "reference.json").write_text(
            json.dumps(dict(passed=passed))
        )
    assert passed
