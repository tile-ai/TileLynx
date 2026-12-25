"""Measure driver verification and isolate the cost of GPU-to-host copies."""

import argparse
import json
import os
from pathlib import Path
import statistics
import time

import torch
import tilelynx
from tilelynx import numerics


def measure(function, repeats):
    """Wall time includes CPU work and completion of GPU work on this device."""
    function()
    samples = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        function()
        torch.cuda.synchronize()
        samples.append(round((time.perf_counter() - start) * 1000, 4))
    return dict(median_ms=statistics.median(samples), samples_ms=samples)


def benchmark(count, repeats, block):
    # Construct both inputs before timing. Nonzero, equal values require
    # the full scan and produce no mismatch rows or output files.
    cpu = torch.arange(count, dtype=torch.float32, device="cpu").remainder_(257)
    reference = cpu.clone()
    gpu, other = cpu.cuda(), reference.cuda()

    def check(a, b):
        result = numerics.check_output(a, b, atol=0, rtol=0)
        if not result["passed"] or result["elements"] != count:
            raise RuntimeError("incomplete output check")

    results = dict(elements=count, bytes_per_tensor=count * cpu.element_size())
    for name, a, b in [
        ("cpu_cpu", cpu, reference),
        ("gpu_cpu", gpu, reference),
        ("gpu_gpu", gpu, other),
    ]:
        results[name] = measure(lambda: check(a, b), repeats)
    # No numeric comparisons in these controls. Include slicing, allocation
    # and synchronization as incurred by synchronous .cpu() per block.
    results["whole_copy"] = measure(gpu.cpu, repeats)
    if block:

        def copy_blocks():
            for start in range(0, count, block):
                gpu[start : start + block].cpu()

        results["block_copy"] = measure(copy_blocks, repeats)
        results["copies_per_tensor"] = (count + block - 1) // block
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--elements", nargs="+", type=int, default=[65536, 262144, 1048576])
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if min(args.elements) < 1 or args.repeats < 1 or os.getenv("TLDBG_OUTPUT"):
        parser.error("Use positive counts and run outside a capture worker")
    block = getattr(numerics, "_CHECK_BLOCK", None)
    result = dict(
        version=tilelynx.__version__,
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
        dtype="float32",
        layout="contiguous",
        block_elements=block,
        repeats=args.repeats,
        warmups=1,
        sizes=[],
    )
    for count in args.elements:
        row = benchmark(count, args.repeats, block)
        result["sizes"].append(row)
        print(count, {k: v["median_ms"] for k, v in row.items() if isinstance(v, dict)}, flush=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
