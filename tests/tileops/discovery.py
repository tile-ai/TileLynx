"""Record actual TileLang invocations; compilation alone never counts as execution."""

from contextlib import contextmanager
import importlib
import inspect
from pathlib import Path
from definitions import track


@contextmanager
def launches(root, kernel_files):
    import tilelang

    jit = importlib.import_module("tilelang.jit")
    original, original_jit = tilelang.compile, jit.compile
    known = {str((root / f["path"]).resolve()): f["path"] for f in kernel_files}
    evidence = dict(compiles=[], launches=[])

    def compile_wrapper(prim_func, *args, **kwargs):
        candidates = []
        locations = []
        for frame in inspect.stack(context=0):
            path = str(Path(frame.filename).resolve())
            if path in known and known[path] not in candidates:
                candidates.append(known[path])
            obj = frame.frame.f_locals.get("self")
            if type(obj).__module__.startswith("tilelang.jit"):
                func = getattr(obj, "func", None)
                func = getattr(func, "orig_func", func)
                if inspect.isfunction(func):
                    fp = str(Path(func.__code__.co_filename).resolve())
                    if fp in known:
                        location = dict(file=known[fp], line=func.__code__.co_firstlineno)
                        if location not in locations:
                            locations.append(location)
        # The JIT callable's original source is stronger than an outer caller
        # frame (shared builders are often invoked from a different file).
        if locations:
            candidates = list(dict.fromkeys(loc["file"] for loc in locations))
        definition = locate_definition(prim_func)
        if definition:
            candidates = [definition["file"]]
        signature = inspect.signature(original).bind(prim_func, *args, **kwargs)
        out = signature.arguments.get("out_idx")
        if prim_func.attrs and "tilelang_out_idx" in prim_func.attrs:
            out = list(prim_func.attrs["tilelang_out_idx"])
        out = [] if out is None else [out] if isinstance(out, int) else list(out)
        output_indices = [int(i) % len(prim_func.params) for i in out]
        out = set(output_indices)
        inputs = []
        for i, param in enumerate(prim_func.params):
            if i in out:
                continue
            buf = prim_func.buffer_map.get(param)
            inputs.append(
                dict(
                    name=str(buf.name if buf is not None else param.name),
                    parameter_name=str(param.name),
                    tensor=buf is not None,
                    dtype=str(buf.dtype if buf is not None else param.dtype),
                    rank=len(buf.shape) if buf is not None else 0,
                )
            )
        kernel = original(prim_func, *args, **kwargs)
        returned = []
        for index in output_indices:
            param = prim_func.params[index]
            buf = prim_func.buffer_map.get(param)
            if buf is not None:
                returned.append(
                    dict(
                        name=str(buf.name),
                        parameter_name=str(param.name),
                        tensor=True,
                        dtype=str(buf.dtype),
                        rank=len(buf.shape),
                    )
                )
        cid = len(evidence["compiles"])
        evidence["compiles"].append(
            dict(
                compile=cid,
                source_candidates=candidates,
                function=str(prim_func.attrs["global_symbol"]),
                build_locations=locations,
                definition_location=definition,
                inputs=inputs,
                returned=returned,
            )
        )

        class Proxy:
            def __getattr__(self, name):
                return getattr(kernel, name)

            def __call__(self, *values, **launch_kwargs):
                result = kernel(*values, **launch_kwargs)
                import torch

                torch.cuda.synchronize()
                evidence["launches"].append(dict(launch=len(evidence["launches"]), compile=cid))
                return result

        return Proxy()

    tilelang.compile = jit.compile = compile_wrapper
    try:
        import tilelang.language as language

        with track(language, root) as locate_definition:
            yield evidence
    finally:
        tilelang.compile, jit.compile = original, original_jit


def executed_files(evidence):
    files = set()
    for launch in evidence["launches"]:
        candidates = evidence["compiles"][launch["compile"]]["source_candidates"]
        if len(candidates) != 1:
            raise ValueError(f"Ambiguous or missing executed source: {candidates}")
        files.add(candidates[0])
    if not files:
        raise ValueError("No TileLang kernel was executed")
    return sorted(files)
