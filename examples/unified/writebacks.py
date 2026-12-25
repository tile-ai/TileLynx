"""Small result-writeback cases with known CTA ownership and real consumers."""

import argparse
import json
import os
from pathlib import Path

import torch
import tilelang
import tilelang.language as T


def copy_kernel():
    @T.prim_func
    def copy_main(A: T.Tensor((9, 7), "int32"), C: T.Tensor((9, 7), "int32")):
        with T.Kernel(3, 2, threads=32) as (bx, by):
            tile = T.alloc_fragment((4, 4), "int32")
            T.copy(A[bx * 4, by * 4], tile)
            T.copy(tile, C[bx * 4, by * 4])

    return copy_main


def nested_kernel():
    @T.prim_func
    def nested_main(A: T.Tensor((9, 7), "int32"), C: T.Tensor((9, 7), "int32")):
        with T.Kernel(3, 2, threads=32) as (bx, by):
            for outer in T.serial(2):
                for inner in T.serial(2):
                    if (outer + inner) % 2 == 0:
                        for i, j in T.Parallel(4, 4):
                            if bx * 4 + i < 9 and by * 4 + j < 7:
                                C[bx * 4 + i, by * 4 + j] = A[bx * 4 + i, by * 4 + j]
                    else:
                        for i, j in T.Parallel(4, 4):
                            if bx * 4 + i < 9 and by * 4 + j < 7:
                                C[bx * 4 + i, by * 4 + j] = A[bx * 4 + i, by * 4 + j]

    return nested_main


def atomic_kernel():
    @T.prim_func
    def atomic_main(A: T.Tensor((9, 7), "int32"), C: T.Tensor((9, 7), "int32")):
        with T.Kernel(3, 2, threads=32) as (bx, by):
            tx = T.get_thread_binding()
            if tx == 0:
                T.atomic_add(C[0, 0], 1)

    return atomic_main


def overlap_kernel():
    @T.prim_func
    def overlap_main(A: T.Tensor((9, 7), "int32"), C: T.Tensor((9, 7), "int32")):
        with T.Kernel(3, 2, threads=32) as (bx, by):
            tx = T.get_thread_binding()
            if tx == 0:
                C[0, 0] = 7

    return overlap_main


def repeat_kernel():
    @T.prim_func
    def repeat_main(A: T.Tensor((9, 7), "int32"), C: T.Tensor((9, 7), "int32")):
        with T.Kernel(3, 2, threads=32) as (bx, by):
            for k in T.serial(8):
                for i, j in T.Parallel(4, 4):
                    if bx * 4 + i < 9 and by * 4 + j < 7:
                        C[bx * 4 + i, by * 4 + j] = A[bx * 4 + i, by * 4 + j]

    return repeat_main


def branch_kernel():
    @T.prim_func
    def branch_main(A: T.Tensor((9, 7), "int32"), C: T.Tensor((9, 7), "int32")):
        with T.Kernel(3, 2, threads=32) as (bx, by):
            if bx < 2:
                for i, j in T.Parallel(4, 4):
                    if bx * 4 + i < 9 and by * 4 + j < 7:
                        C[bx * 4 + i, by * 4 + j] = A[bx * 4 + i, by * 4 + j]

    return branch_main


def dynamic_kernel():
    @T.prim_func
    def dynamic_main(A: T.Tensor((9, 7), "int32"), C: T.Tensor((9, 7), "int32"), n: T.int32):
        with T.Kernel(T.ceildiv(n, 4), 2, threads=32) as (bx, by):
            for i, j in T.Parallel(4, 4):
                if bx * 4 + i < n and by * 4 + j < 7:
                    C[bx * 4 + i, by * 4 + j] = A[bx * 4 + i, by * 4 + j]

    return dynamic_main


def inactive_kernel():
    @T.prim_func
    def inactive_main(A: T.Tensor((9, 7), "int32"), C: T.Tensor((9, 7), "int32")):
        with T.Kernel(3, 2, threads=32) as (bx, by):
            if False:
                C[0, 0] = 1
            for i, j in T.Parallel(4, 4):
                if bx * 4 + i < 9 and by * 4 + j < 7:
                    C[bx * 4 + i, by * 4 + j] = A[bx * 4 + i, by * 4 + j]

    return inactive_main


def pipeline_kernel():
    @T.prim_func
    def pipeline_main(A: T.Tensor((9, 7), "int32"), C: T.Tensor((9, 7), "int32")):
        with T.Kernel(3, 2, threads=32) as (bx, by):
            tile = T.alloc_shared((4, 4), "int32")
            for k in T.Pipelined(2, num_stages=2):
                T.copy(A[bx * 4, by * 4], tile, prefer_instruction="sync")
                T.copy(tile, C[bx * 4, by * 4], prefer_instruction="sync")

    return pipeline_main


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case",
        choices=(
            "copy",
            "nested",
            "atomic",
            "overlap",
            "repeat",
            "branch",
            "dynamic",
            "inactive",
            "pipeline",
            "alias",
        ),
        default="copy",
    )
    args = parser.parse_args()
    factory = dict(
        copy=copy_kernel,
        nested=nested_kernel,
        atomic=atomic_kernel,
        overlap=overlap_kernel,
        repeat=repeat_kernel,
        branch=branch_kernel,
        dynamic=dynamic_kernel,
        inactive=inactive_kernel,
        pipeline=pipeline_kernel,
        alias=copy_kernel,
    )[args.case]
    kernel = tilelang.compile(factory(), target="cuda")
    passed = True
    for launch in range(2):
        a = torch.arange(63, device="cuda", dtype=torch.int32).reshape(9, 7) + launch
        c = a if args.case == "alias" else torch.zeros_like(a)
        n = 9 if launch == 0 else 5
        kernel(a, c, n) if args.case == "dynamic" else kernel(a, c)
        expected = a.clone() if args.case not in {"atomic", "overlap"} else torch.zeros_like(a)
        if args.case == "branch":
            expected[8:] = 0
        if args.case == "dynamic":
            expected[n:] = 0
        if args.case == "atomic":
            expected[0, 0] = 6
        if args.case == "overlap":
            expected[0, 0] = 7
        passed = passed and torch.equal(c, expected)
    if os.environ.get("TLDBG_OUTPUT"):
        (Path(os.environ["TLDBG_OUTPUT"]) / "reference.json").write_text(
            json.dumps(dict(passed=passed))
        )
    assert passed
