"""Delegate workload semantics and tensor generation to TileOPs."""

from pathlib import Path
from inventory import git, save, sha
from serialization import encode


def map_tensors(tree, transform):
    """Preserve call scalars, optional inputs and nested tensor sequences."""
    import torch

    if isinstance(tree, torch.Tensor):
        return transform(tree)
    if isinstance(tree, dict):
        return {key: map_tensors(value, transform) for key, value in tree.items()}
    if isinstance(tree, (list, tuple)):
        return type(tree)(map_tensors(value, transform) for value in tree)
    return tree


def resolve(name, label, dtype_case, row_index=None):
    from tileops.manifest import load_manifest, load_adts, entry_plan, instantiate

    entry = load_manifest()[name]
    if entry["status"] != "implemented":
        raise ValueError("The selected manifest entry is not implemented")
    rows = [
        r
        for i, r in enumerate(entry["workloads"])
        if r["label"] == label
        and dtype_case in (r.get("dtype_cases") or [{}])
        and (row_index is None or i == row_index)
    ]
    if len(rows) != 1 or dtype_case not in (rows[0].get("dtype_cases") or [{}]):
        raise ValueError("Workload/dtype selection is absent or ambiguous")
    return instantiate(entry_plan(name, entry, load_adts()), rows[0], dtype_case), entry, rows[0]


def prepare(
    root,
    output,
    name,
    label,
    dtype_case,
    seed,
    scenario="rms",
    max_bytes=None,
    row_index=None,
    generation_device="cpu",
):
    import torch
    from tileops.manifest import manifest_files, load_adts

    call, entry, row = resolve(name, label, dtype_case, row_index)
    if max_bytes is not None and tensor_bytes(call) > max_bytes:
        raise ValueError(
            "resource_limit: manifest input/output tensors exceed the configured byte budget"
        )
    torch.manual_seed(seed)
    if scenario == "upstream-op":
        import sys

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.utils.deterministic.fill_uninitialized_memory = True
        sys.path.insert(0, str(root))
        from benchmarks._cases import entry as benchmark_entry

        factory = benchmark_entry(name)
        from workloads.calls import call_workload

        workload, values = generate_workload(
            factory, call, generation_device, build=call_workload(name)
        )
        tensors = align_inputs(call, values)
        # The constructor can consume tensors absent from forward(), such as
        # LongRoPE rescale_factors. Freeze the generator's exact values too.
        tensors.update(constructor_tensors(call, workload))
        input_policy = f"pinned benchmark workload generator on {generation_device}"
    else:
        tensors = call.materialize("cpu")
        input_policy = "manifest materialize(cpu)"
    torch.save(map_tensors(tensors, lambda t: t.cpu()), output / "inputs.pt")
    spec = dict(
        op=name,
        workload=label,
        dtype_case=dtype_case,
        case_id=call.case_id,
        seed=seed,
        tileops=str(root),
        tileops_revision=git(root, "rev-parse", "HEAD"),
        target="builtin",
        row=row,
        row_index=row_index,
        entry=entry,
        scenario=scenario,
        input_policy=input_policy,
        input_device=generation_device,
        inputs=map_tensors(tensors, lambda t: dict(shape=list(t.shape), dtype=str(t.dtype))),
        input_sha256=sha(output / "inputs.pt"),
        manifest_sha256={str(p.relative_to(root)): sha(p) for p in map(Path, manifest_files())},
    )
    # Keep the shared type declarations alongside the selected entry.
    spec["adts"] = load_adts()
    save(output / "case.json", encode(spec))
    return spec


def align_inputs(call, values):
    """Some upstream generators omit absent trailing optional inputs."""
    names = list(call.signature.inputs)
    if len(values) == len(names):
        return dict(zip(names, values))
    present = [name for name in names if call.specs[name] is not None]
    if len(values) != len(present):
        raise ValueError("Upstream workload input count differs from its manifest signature")
    bound = dict(zip(present, values))
    return {name: bound.get(name) for name in names}


def constructor_tensors(call, workload):
    generated = getattr(workload, "tensors", {})
    result = {}
    for name in getattr(call.signature, "ctor_tensors", ()):
        if name in generated:
            result[name] = generated[name]
        elif call.specs[name] is None:
            result[name] = None
        else:
            raise ValueError(f"No frozen constructor tensor supplied by workload: {name}")
    return result


def generate_workload(factory, call, device, *, build=None):
    """Construction may allocate tensors too; scope both construction and inputs."""
    from workloads.device import run_device, set_run_device

    previous = run_device()
    set_run_device(device)
    try:
        workload = (build or factory.workload)(call)
        values = factory.inputs(workload) if factory.inputs is not None else workload.gen_inputs()
        return workload, values
    finally:
        set_run_device(previous)


def tensor_bytes(call):
    import math
    import torch

    return sum(
        math.prod(s.shape) * getattr(torch, s.dtype).itemsize
        for spec in call.specs.values()
        if spec is not None
        for s in (spec if isinstance(spec, tuple) else (spec,))
    )


def catalog():
    """Keep every declared call; pick small rows without rewriting their shapes."""
    from tileops.manifest import load_manifest, load_adts, entry_plan, instantiate

    result = []
    for name, entry in sorted(load_manifest().items()):
        op = dict(op=name, family=entry["family"], status=entry["status"], cases=[])
        result.append(op)
        if entry["status"] != "implemented":
            continue
        try:
            plan = entry_plan(name, entry, load_adts())
            for row_index, row in enumerate(entry["workloads"]):
                for dtype in row.get("dtype_cases") or [{}]:
                    item = dict(workload=row["label"], row_index=row_index, dtype_case=dtype)
                    op["cases"].append(item)
                    try:
                        call = instantiate(plan, row, dtype)
                        item.update(case_id=call.case_id, tensor_bytes=tensor_bytes(call))
                    except Exception as exc:
                        item.update(error=f"{type(exc).__name__}: {exc}")
        except Exception as exc:
            op["error"] = f"{type(exc).__name__}: {exc}"
    return result
