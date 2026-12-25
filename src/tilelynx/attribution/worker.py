"""Isolated worker. Redirect only one call through a private launch ABI."""

from pathlib import Path

from ..capture import save_json
from ..instrument import digest
from ..runtime.unified_capture import read, save_values, worker as run_driver
from ..runtime.parameters import parameters, bind
from . import emit
from .protocol import bounds


class _HashOnly:
    def write(self, path, raw):
        return digest(raw)


class Replay:
    def __init__(self, folder):
        self.folder = folder
        req = read(folder / "replay.json")
        self.plan, self.token = req["plan"], req["token"]
        self.target, self.expected = req["target"], req["expected"]
        self.symbols = self.expected["symbols"]
        self.build_id = self.expected["compile"]["build"]
        self.launch = self.target["launch"]
        self.public = None
        self.private = None
        self.domain = None
        self.sites, self.buffers = {}, {}
        self.saved = None

    def invalid(self, reason):
        save_json(self.folder / "invalid.json", dict(reason=reason))
        raise ValueError(reason)

    def require(self, name, actual):
        if self.expected[name] != actual:
            self.invalid(f"{name} differs from original launch")

    def dispatch(self, metadata, bound_args, compile_fn, values, inputs):
        import torch

        self.require("compile", metadata)
        # A driver-side pass can retain the build ID and signature while
        # changing which CTA writes a value. The sibling predates that pass.
        function_arg = next(iter(bound_args.arguments))
        if self.public is None or not self.public.same_as(bound_args.arguments[function_arg]):
            self.invalid(
                "compile received a different PrimFunc from the original decorated function"
            )
        path = self.folder / "compiles" / str(metadata["compile"])
        self.require("settings", read(path / "compile.json"))
        self.require("cuda", digest((path / "kernel.cu").read_bytes()))
        env = read(self.folder / "environment.json")
        self.require("environment", {k: env[k] for k in self.expected["environment"]})
        if self.private is None or self.domain is None or self.saved is not None:
            raise ValueError("targeted build missing or reused")
        self.require("domain", self.domain)
        bounds(self.plan, self.domain, self.sites, self.target)
        if any(
            isinstance(v, torch.Tensor) and v.device.index != torch.cuda.current_device()
            for v in values
        ):
            raise ValueError("replay requires inputs on the current CUDA device")
        before = save_values(values, self.folder, "before", store=_HashOnly())
        self.require("before", before)
        self.require("symbols", bind(metadata["parameters"], before, inputs))
        private = self.private
        if parameters(private)[:-2] != metadata["parameters"]:
            raise ValueError("private ABI differs from original signature")
        # Changing the argument count must not re-interpret -1 as the log.
        outputs = metadata["outputs"]
        if private.attrs and "tilelang_out_idx" in private.attrs:
            private = private.without_attr("tilelang_out_idx")
        bound_args.arguments[function_arg] = private
        bound_args.arguments["out_idx"] = outputs or None
        debug = compile_fn(*bound_args.args, **bound_args.kwargs)
        (self.folder / "private.cu").write_text(debug.get_kernel_source(), encoding="utf-8")
        control = torch.zeros(3, dtype=torch.int64, device="cuda")
        records = torch.zeros(
            (self.plan["capacity"], self.plan["width"]), dtype=torch.int64, device="cuda"
        )
        result = debug(*values, control, records)
        torch.cuda.current_stream().synchronize()
        returned = (
            [] if result is None else [result] if isinstance(result, torch.Tensor) else list(result)
        )
        if len(returned) != len(outputs):
            raise ValueError("private launch changed return count")
        matrix = [*values, *returned][self.target["snapshot"]]
        if (
            list(matrix.shape) != self.target["shape"]
            or list(matrix.stride()) != self.target["stride"]
            or matrix.storage_offset() != self.target["storage_offset"]
            or str(matrix.dtype).removeprefix("torch.") != self.target["dtype"]
        ):
            raise ValueError("private launch returned a different tensor layout")
        raw = (
            matrix[tuple(self.plan["query"])]
            .detach()
            .reshape(1)
            .view(torch.uint8)
            .cpu()
            .numpy()
            .tobytes()
        )
        self.saved = dict(
            domain=self.domain,
            sites=self.sites,
            control=control.tolist(),
            records=records.tolist(),
            sample=raw.hex(),
            before=before,
        )
        return result


def worker(folder):
    folder = Path(folder).resolve()
    replay = Replay(folder)
    handle = emit.session.set(replay)
    try:
        run_driver(folder, replay=replay)
        execution = read(folder / "execution.json")
        replay.require("launches", execution["launches"])
        if not execution["restored"] or replay.saved is None:
            raise ValueError("target launch did not execute or source hook not restored")
        save_json(folder / "observed.json", replay.saved)
    finally:
        emit.session.reset(handle)
