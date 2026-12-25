"""Controlled replay of the pinned IndexedExpertMLP route-metadata producer.

The oracle checks counts and rank/list consistency, not a preferred atomic order.
This is a test driver, not a general launch-replay API.
"""

import argparse
import json
import os
from pathlib import Path
import sys


def validate(ids, metadata, initial, experts):
    import torch

    routes = ids.flatten().long()
    count = torch.bincount(routes, minlength=experts)
    tokens = ids.shape[0]
    ranks = metadata[experts : experts + routes.numel()].long()
    lists = metadata[experts + routes.numel() :].reshape(experts, tokens)
    original_lists = initial[experts + routes.numel() :].reshape(experts, tokens)
    if not torch.equal(metadata[:experts].long(), count):
        return False
    for expert in range(experts):
        selected = torch.nonzero(routes == expert).flatten()
        assigned = ranks[selected]
        if not torch.equal(assigned.sort().values, torch.arange(len(selected))):
            return False
        valid = assigned < tokens
        if not torch.equal(lists[expert, assigned[valid]].long(), selected[valid]):
            return False
        filled = min(len(selected), tokens)
        if not torch.equal(lists[expert, filled:], original_lists[expert, filled:]):
            return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tileops", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.tileops / "src"))
    from tilelynx.runtime.unified_evidence import snapshots
    from tilelynx.unified_analysis import load_values
    import torch
    from tileops._kernels.moe.indexed_expert_gemm import _route_stats

    items = snapshots(args.snapshot, "before")
    if (
        len(items) != 2
        or [x["alias_group"] for x in items] != [0, 1]
        or any(
            x["storage_offset"] != 0 or x["bytes"] != x["storage_bytes"] or x["dtype"] != "int32"
            for x in items
        )
    ):
        raise ValueError("Replay fixture requires two independent contiguous int32 storages")
    ids, initial = load_values(args.snapshot, "before")
    if (
        ids.shape != (32, 8)
        or initial.shape != (4480,)
        or not ids.is_contiguous()
        or not initial.is_contiguous()
    ):
        raise ValueError("Replay fixture differs from pinned workload")
    kernel = _route_stats(32, 8, 128)(threads=128)
    checks = []
    for _ in range(4):
        x, metadata = ids.cuda(), initial.cuda()
        kernel(x, metadata)
        torch.cuda.synchronize()
        actual = metadata.cpu()
        correct = torch.equal(x.cpu(), ids) and validate(ids, actual, initial, 128)
        faulty = actual.clone()
        faulty[0] += 1
        rank_fault = actual.clone()
        rank_fault[128] = -1
        checks.append(
            dict(
                passed=bool(correct),
                wrong_count_rejected=not validate(ids, faulty, initial, 128),
                wrong_rank_rejected=not validate(ids, rank_fault, initial, 128),
            )
        )
    result = dict(
        passed=all(all(c.values()) for c in checks),
        oracle="Independent route counts, rank permutation and inverse expert lists",
        input_sha256=[x["sha256"] for x in items],
        replays=checks,
    )
    (Path(os.environ["TLDBG_OUTPUT"]) / "reference.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
