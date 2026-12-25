"""One fresh process per manifest invocation, used unchanged by discovery and capture."""

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path

from inventory import attach, git, save, sha
from manifest_workloads import resolve, map_tensors
from discovery import launches
import references
from serialization import decode, encode


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--case", required=True)
    p.add_argument("--discover", action="store_true")
    args = p.parse_args()
    case_path = Path(args.case).resolve()
    spec = decode(json.loads(case_path.read_text()))
    root = attach(spec["tileops"])
    if (
        git(root, "rev-parse", "HEAD") != spec["tileops_revision"]
        or sha(case_path.parent / "inputs.pt") != spec["input_sha256"]
    ):
        raise ValueError("Upstream revision or input fixture changed")
    import torch
    import tilelang

    # Keep numerical references consistent with the capture worker, and make
    # internal empty workspaces reproducible without overwriting kernel inputs.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.utils.deterministic.fill_uninitialized_memory = True
    from tileops.backend import BUILTIN
    from tileops.manifest import op_class

    call, entry, _ = resolve(
        spec["op"], spec["workload"], spec["dtype_case"], spec.get("row_index")
    )
    if encode(entry) != encode(spec["entry"]):
        raise ValueError("Manifest entry changed")
    cpu = torch.load(case_path.parent / "inputs.pt", map_location="cpu", weights_only=True)
    torch.manual_seed(spec["seed"])
    torch.cuda.manual_seed_all(spec["seed"])
    tensors = {
        n: map_tensors(t, lambda x: x.to("cpu" if getattr(call.specs[n], "cpu", False) else "cuda"))
        for n, t in cpu.items()
    }
    positional, keywords = call.signature.forward_arguments(
        tensors[n] for n in call.signature.inputs
    )
    files = json.loads((case_path.parent / "inventory.json").read_text())
    with launches(root, files) if args.discover else nullcontext() as evidence:
        op = op_class(spec["op"], entry)(**call.arguments(), target=BUILTIN)
        if spec.get("scenario") == "upstream-op":
            from upstream_reference import Invocation

            invocation = Invocation(root, spec["op"], call, op, tensors)
            output = invocation.run()
        else:
            output = op(*positional, **keywords)
        torch.cuda.synchronize()
    eps = spec["row"].get("eps")
    eps = torch.finfo(torch.float32).eps if eps is None else eps
    result = (
        invocation.check(output)
        if spec.get("scenario") == "upstream-op"
        else references.check(spec, call, cpu, output)
    )
    destination = (
        case_path.parent / "discovery" if args.discover else Path(os.environ["TLDBG_OUTPUT"])
    )
    destination.mkdir(parents=True, exist_ok=True)
    save(destination / "reference.json", result)
    if args.discover:
        save(destination / "execution.json", evidence)
        save(
            destination / "environment.json",
            dict(
                python=__import__("platform").python_version(),
                tilelang=tilelang.__version__,
                torch=torch.__version__,
                gpu=torch.cuda.get_device_name(0),
                cuda=torch.version.cuda,
            ),
        )
    if result["passed"] is False and spec.get("scenario", "rms") == "rms":
        raise ValueError("Manifest invocation differs from independent RMSNorm reference")


if __name__ == "__main__":
    main()
