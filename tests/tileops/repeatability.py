"""Compare fresh uninstrumented Op runs using an existing frozen fixture."""

import argparse
import importlib
import inspect
import json
import os
from pathlib import Path
import runpy
import sys

from inventory import save, sha
from processes import run

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def worker(case, output, watches):
    import torch
    import tilelang
    from upstream_reference import Invocation
    from tilelynx.runtime.unified_capture import save_values

    jit = importlib.import_module("tilelang.jit")
    original, original_jit = tilelang.compile, jit.compile
    original_run = Invocation.run
    compiles, launches, snapshots = [], [], {}
    output_structure = None
    os.environ["TLDBG_OUTPUT"] = str(output)

    def snapshot(key, values):
        folder = output / key
        folder.mkdir(parents=True)
        snapshots[key] = save_values(values, folder, "values")

    def compile_wrapper(prim_func, *args, **kwargs):
        # Forward the original PrimFunc, arguments and pass configuration unchanged.
        kernel = original(prim_func, *args, **kwargs)
        cid = len(compiles)
        source = kernel.get_kernel_source()
        (output / f"kernel-{cid}.cu").write_text(source)
        out_idx = (
            inspect.signature(original).bind(prim_func, *args, **kwargs).arguments.get("out_idx")
        )
        if prim_func.attrs and "tilelang_out_idx" in prim_func.attrs:
            out_idx = list(prim_func.attrs["tilelang_out_idx"])
        outputs = (
            [] if out_idx is None else [out_idx] if isinstance(out_idx, int) else list(out_idx)
        )
        outputs = {int(i) % len(prim_func.params) for i in outputs}
        names = [
            str(prim_func.buffer_map[p].name) if p in prim_func.buffer_map else str(p.name)
            for i, p in enumerate(prim_func.params)
            if i not in outputs
        ]
        signature = inspect.Signature(
            [inspect.Parameter(n, inspect.Parameter.POSITIONAL_OR_KEYWORD) for n in names]
        )
        compiles.append(
            dict(
                compile=cid,
                function=str(prim_func.attrs["global_symbol"]),
                input_names=names,
                cuda_sha256=sha(output / f"kernel-{cid}.cu"),
            )
        )

        class Proxy:
            def __getattr__(self, name):
                return getattr(kernel, name)

            def __call__(self, *values, **launch_kwargs):
                lid = len(launches)
                bound = signature.bind(*values, **launch_kwargs)
                for launch, index in watches:
                    if launch == lid:
                        snapshot(f"launch-{lid}-input-{index}", [bound.arguments[names[index]]])
                result = kernel(*values, **launch_kwargs)
                torch.cuda.synchronize()
                launches.append(dict(launch=lid, compile=cid))
                return result

        return Proxy()

    def invoke(self):
        nonlocal output_structure
        result = original_run(self)
        values = []

        def flatten(value):
            if value is None:
                return dict(kind="none")
            if isinstance(value, (tuple, list)):
                return dict(kind=type(value).__name__, children=[flatten(child) for child in value])
            if isinstance(value, dict):
                return dict(
                    kind="dict", children={key: flatten(child) for key, child in value.items()}
                )
            values.append(value)
            return dict(kind="value", index=len(values) - 1)

        output_structure = flatten(result)
        snapshot("output", values)
        return result

    tilelang.compile = jit.compile = compile_wrapper
    Invocation.run = invoke
    try:
        sys.argv = [str(HERE / "driver.py"), "--case", str(case)]
        runpy.run_path(str(HERE / "driver.py"), run_name="__main__")
        expected = {f"launch-{lid}-input-{index}" for lid, index in watches} | {"output"}
        if set(snapshots) != expected:
            raise ValueError("Requested watch was not executed")
        save(
            output / "execution.json",
            dict(
                compiles=compiles,
                launches=launches,
                snapshots=snapshots,
                output_structure=output_structure,
            ),
        )
        save(
            output / "environment.json",
            dict(
                tilelang=tilelang.__version__,
                torch=torch.__version__,
                gpu=torch.cuda.get_device_name(0),
                cuda=torch.version.cuda,
            ),
        )
    finally:
        tilelang.compile, jit.compile = original, original_jit
        Invocation.run = original_run


def compare(left, right):
    import torch

    def read(p):
        return json.loads(p.read_text())

    a, b = read(left / "execution.json"), read(right / "execution.json")
    if a["compiles"] != b["compiles"] or a["launches"] != b["launches"]:
        raise ValueError("Compiled CUDA or launch identities differ")
    if set(a["snapshots"]) != set(b["snapshots"]):
        raise ValueError("Snapshot identities differ")
    if a.get("output_structure") != b.get("output_structure"):
        raise ValueError("Output structures differ")
    comparisons = []
    for key, xs in a["snapshots"].items():
        ys = b["snapshots"][key]
        if len(xs) != len(ys):
            raise ValueError("Snapshot arity differs")
        for index, (x, y) in enumerate(zip(xs, ys)):
            ignored = {"sha256"}
            if {k: v for k, v in x.items() if k not in ignored} != {
                k: v for k, v in y.items() if k not in ignored
            }:
                raise ValueError("Snapshot structure differs")
            item = dict(
                snapshot=key,
                index=index,
                dtype=x["dtype"],
                shape=x.get("shape"),
                bitwise_equal=x.get("sha256") == y.get("sha256"),
            )
            if x["kind"] == "tensor":
                dtype = getattr(torch, x["dtype"])
                u = torch.frombuffer(bytearray((left / key / x["file"]).read_bytes()), dtype=dtype)
                v = torch.frombuffer(bytearray((right / key / y["file"]).read_bytes()), dtype=dtype)
                equal = u == v
                if u.is_floating_point():
                    equal |= torch.isnan(u) & torch.isnan(v)
                    finite = torch.isfinite(u) & torch.isfinite(v)
                    item["max_abs_finite"] = (
                        float((u[finite].double() - v[finite].double()).abs().max())
                        if finite.any()
                        else None
                    )
                    item["nonfinite_pattern_equal"] = bool(
                        torch.equal(torch.isfinite(u), torch.isfinite(v))
                    )
                else:
                    item["sorted_equal"] = bool(torch.equal(u.sort().values, v.sort().values))
                item.update(elements=u.numel(), different_elements=int((~equal).sum()))
            comparisons.append(item)
    return dict(
        compiled_cuda_equal=True,
        launch_sequence_equal=True,
        comparisons=comparisons,
        references=[read(p / "reference.json") for p in (left, right)],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case", type=Path, required=True, help="Existing case.json with its frozen inputs.pt"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument(
        "--watch", action="append", default=[], help="Zero-based launch:input index"
    )
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    watches = [tuple(map(int, s.split(":"))) for s in args.watch]
    if any(len(w) != 2 or min(w) < 0 for w in watches) or len(set(watches)) != len(watches):
        parser.error("Watches must be unique nonnegative launch:input pairs")
    case, output = args.case.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    if args.worker:
        worker(case, output, watches)
        return
    identity = dict(
        case_sha256=sha(case),
        inputs_sha256=sha(case.parent / "inputs.pt"),
        script_sha256=sha(Path(__file__)),
        watches=watches,
        scope="Two fresh processes, original source and PrimFunc; host-side snapshots only",
        gpu=args.gpu,
    )
    save(output / "identity.json", identity)
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=str(args.gpu),
        TILELANG_DISABLE_CACHE="1",
        PYTHONHASHSEED="0",
    )
    for index in range(2):
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            "--case",
            str(case),
            "--output",
            str(output / str(index)),
            "--gpu",
            str(args.gpu),
        ]
        for value in args.watch:
            command.extend(["--watch", value])
        run(command, output, f"run-{index}", env, args.timeout, ROOT)
        print(f"Completed baseline {index + 1}: {case.parent.name}", flush=True)
    if identity["case_sha256"] != sha(case) or identity["inputs_sha256"] != sha(
        case.parent / "inputs.pt"
    ):
        raise ValueError("Fixture changed during repeatability test")
    result = compare(output / "0", output / "1")
    save(output / "comparison.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
