"""Persist compiler products for each captured kernel."""

from .capture import save_json


def export(kernel, prim_func, folder, outputs):
    """Save compiler products verbatim; do not interpret device IR/layouts."""
    import tvm

    if kernel.artifact is None or kernel.artifact.device_mod is None:
        raise ValueError("compiled artifact missing; cache must be disabled")
    for name, obj in (("frontend", prim_func), ("device", kernel.artifact.device_mod)):
        (folder / f"{name}.py").write_text(obj.script(), encoding="utf-8")
        (folder / f"{name}.json").write_text(tvm.ir.save_json(obj), encoding="utf-8")
    (folder / "kernel.cu").write_text(kernel.get_kernel_source(), encoding="utf-8")
    save_json(
        folder / "compile.json",
        dict(
            target=str(kernel.target),
            execution_backend=kernel.execution_backend,
            pass_configs={str(k): str(v) for k, v in (kernel.pass_configs or {}).items()},
            compile_flags=list(kernel.compile_flags or []),
            out_idx=outputs,
        ),
    )
