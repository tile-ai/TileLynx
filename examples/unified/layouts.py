"""Shared identity/padding/XOR layouts and a fragment, with known values."""

import argparse
import json
import os
from pathlib import Path

import torch
import tilelang
import tilelang.language as T


def build(kind):
    @T.prim_func
    def main(x: T.Tensor((8, 16), "float32"), y: T.Tensor((8, 16), "float32")):
        with T.Kernel(1, threads=32):
            shared = T.alloc_shared((8, 16), "float32")
            frag = T.alloc_fragment((8, 16), "float32")
            if kind == "padding":
                T.annotate_layout({shared: T.Layout((8, 16), lambda i, j: (i, j + i))})
            elif kind == "swizzle":
                T.annotate_layout({shared: T.Layout((8, 16), lambda i, j: (i, j ^ (i % 4)))})
            T.copy(x, shared)
            T.copy(shared, frag)
            T.copy(frag, y)

    return main


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=("identity", "padding", "swizzle"), default="identity")
    args = parser.parse_args()
    x = torch.arange(128, device="cuda", dtype=torch.float32).reshape(8, 16)
    y = tilelang.compile(build(args.kind), out_idx=[1], target="cuda")(x)
    passed = torch.equal(x, y)
    if os.environ.get("TLDBG_OUTPUT"):
        (Path(os.environ["TLDBG_OUTPUT"]) / "reference.json").write_text(
            json.dumps(dict(passed=passed))
        )
    assert passed
