"""Replay a trusted driver for one verified anomaly, or verify its result offline."""

import json
from pathlib import Path
import secrets
import shutil
import tempfile

from ..analysis import manifest, save
from ..capture import subprocess_worker
from ..instrument import digest, Unsupported
from ..instrumentation.unified import inject
from ..output_analysis import tensors
from ..output_analysis.compare import scan
from ..output_analysis.targets import catalog
from ..output_analysis.writebacks import nonoverlapping
from ..reporting.load import load, read
from ..reporting.locations import load as load_location
from ..runtime.comparison import snapshot_mode
from ..source_analysis.control_flow import prepare
from ..source_analysis.writebacks import discover
from .plan import prepare_plan, pure_output, stage
from .protocol import decode


def _sample(raw, dtype, reference, result):
    actual = dict(raw=raw, shape=[1], dtype=dtype)
    errors = []
    scan(actual, reference, atol=result["atol"], rtol=result["rtol"], emit=errors.append)
    return errors[0] if errors else None


def _query(entry, coordinates):
    with (entry["path"] / "errors.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if coordinates is None or row["coordinates"] == coordinates:
                return row
    raise ValueError("choose an anomaly recorded in errors.jsonl")


def context(data, entry, coordinates, capacity):
    result, capture = entry["result"], data["capture"]
    target = result["target"]
    mode = snapshot_mode(capture)
    if mode != "instrumented":
        raise Unsupported("targeted attribution needs a current schema 3 capture")
    launch, cid = target["launch"], target["compile"]
    version = capture / mode
    orig = read(version / "request.json")
    exp = data["execution"]
    call, compilation = exp["launches"][launch], exp["compiles"][cid]
    if sum(
        t["alias_group"] == target["alias_group"] for t in catalog(capture, launch)
    ) != 1 or not nonoverlapping(target["shape"], target["stride"]):
        raise Unsupported("ambiguous output storage or overlapping target")
    contract = data["contracts"][launch]["points"]
    if not contract or compilation["build"] is None:
        raise Unsupported("select an ordinary point inside the target kernel at capture time")
    domain = dict(grid=contract[0]["grid"], threads=contract[0]["thread_extents"])
    row = _query(entry, coordinates)
    plan = prepare_plan(
        data["source"],
        data["run"]["source_path"],
        {p["kernel_line"] for p in contract},
        target["parameter"],
        row["coordinates"],
        capacity,
    )
    # Even an unselected output could feed a branch deciding who writes the
    # selected target. Auto-allocated storage has no pre-launch snapshot.
    for parameter in compilation["outputs"]:
        if not pure_output(data["source"], plan, parameter):
            raise Unsupported(
                f"parameter {parameter} needs an explicit initialized input or a single unconditional copy destination"
            )
    baseline = capture / "baseline" / "compiles" / str(cid)
    expected = dict(
        compile=compilation,
        before=read(version / "launches" / str(launch) / "before.json"),
        settings=read(baseline / "compile.json"),
        cuda=digest((baseline / "kernel.cu").read_bytes()),
        symbols=call["symbols"],
        domain=domain,
        environment={
            k: data["environment"][k]
            for k in ("device", "tilelang", "torch", "cuda", "nvcc_version", "headers")
        },
        launches=[
            dict(launch=launch["launch"], compile=launch["compile"]) for launch in exp["launches"]
        ],
    )
    rebuild = discover if data["run"].get("writebacks") else prepare
    points = rebuild(data["source"], data["monitor"])
    if points != orig["points"]:
        raise ValueError("original point plan changed")
    # Rebuild from the verified source, never execute staged files from a capture.
    baseline_text = inject(
        data["source"], points, enabled=False, ir_provenance=data["run"].get("ir_provenance", False)
    )
    staged = stage(data["source"], baseline_text, plan)
    actual = tensors.snapshot(capture, target)
    width = len(actual["raw"]) // result["elements"]
    index = row["index"]
    ref = None
    if result["reference_sha256"] is not None:
        original = tensors.reference((entry["path"] / "reference.json").read_bytes())
        if original["shape"] != target["shape"]:
            raise ValueError("reference shape differs")
        ref = dict(shape=[1], dtype=original["dtype"], values=[original["values"][index]])
    sample = actual["raw"][index * width : (index + 1) * width]
    error = _sample(sample, target["dtype"], ref, result)
    if error is None or any(
        row[k] != v for k, v in error.items() if k not in ("coordinates", "index")
    ):
        raise ValueError("saved anomaly does not match capture and reference")
    return dict(
        plan=plan,
        target=target,
        expected=expected,
        staged=staged,
        original=sample.hex(),
        reference=ref,
        driver_args=orig["driver_args"],
        points=points,
    )


def derive(entry, ctx, token, observed):
    target, plan = ctx["target"], ctx["plan"]
    if (
        observed["before"] != ctx["expected"]["before"]
        or observed["domain"] != ctx["expected"]["domain"]
    ):
        raise ValueError("replay inputs or launch domain changed")
    replay = observed["sample"]
    if len(replay) != len(ctx["original"]) or bytes.fromhex(replay).hex() != replay:
        raise ValueError("invalid replay sample")
    error = _sample(bytes.fromhex(replay), target["dtype"], ctx["reference"], entry["result"])
    reproduction = (
        "not_reproduced" if error is None else "exact" if replay == ctx["original"] else "variant"
    )
    writes = decode(plan, target, token, observed)
    if target["parameter"] in ctx["expected"]["compile"]["outputs"] and not writes["hits"]:
        raise ValueError("uninitialized returned output cannot establish zero hits")
    return dict(
        schema="targeted-writeback-v1",
        run_id=entry["result"]["run_id"],
        target=target,
        coordinates=plan["query"],
        capacity=plan["capacity"],
        token=token,
        reproduction=reproduction,
        original_bits="0x" + bytes.fromhex(ctx["original"])[::-1].hex(),
        replay_bits="0x" + bytes.fromhex(replay)[::-1].hex(),
        writes=writes,
        semantics="source write requests during replay only",
    )


def attribute(
    capture,
    location,
    driver,
    output,
    *,
    coordinates=None,
    capacity=64,
    timeout=240,
    source=None,
    driver_args=(),
):
    capture, location, driver, output = map(
        lambda p: Path(p).resolve(), (capture, location, driver, output)
    )
    source = Path(source).resolve() if source else driver
    if any(p == output or p in output.parents or output in p.parents for p in (capture, location)):
        raise ValueError("use a separate attribution output directory")
    if (
        type(timeout) is not int
        or type(capacity) is not int
        or not 1 <= timeout
        or not 1 <= capacity <= 65536
    ):
        raise ValueError("invalid timeout or record capacity")
    if coordinates is not None and any(type(x) is not int or x < 0 for x in coordinates):
        raise ValueError("expected nonnegative integer coordinates")
    data = load(capture)
    entry = load_location(location, data)
    run = data["run"]
    if (
        digest(driver.read_bytes()) != run["driver_sha256"]
        or digest(source.read_text(encoding="utf-8").encode()) != run["source_sha256"]
    ):
        raise ValueError("trusted driver/source differs from capture")
    ctx = context(data, entry, coordinates, capacity)
    if list(driver_args) != ctx["driver_args"]:
        raise ValueError("pass the original driver arguments after --")
    token = secrets.randbelow(2**63 - 1) + 1
    output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix="tilelynx-") as tmp:
        folder = Path(tmp)
        (folder / "source").mkdir()
        (folder / "source/instrumented.py").write_text(ctx["staged"], encoding="utf-8")
        save(
            folder / "request.json",
            dict(
                mode="targeted",
                source_path=str(source),
                driver=str(driver),
                driver_args=list(driver_args),
                source_sha256=run["source_sha256"],
                driver_sha256=run["driver_sha256"],
                points=ctx["points"],
            ),
        )
        save(
            folder / "replay.json",
            dict(plan=ctx["plan"], target=ctx["target"], token=token, expected=ctx["expected"]),
        )
        try:
            subprocess_worker(folder, timeout, command_name="_attribute_worker")
            observed = read(folder / "observed.json")
            result = derive(entry, ctx, token, observed)
            if manifest(capture) != data["capture_hashes"] or manifest(location) != entry["hashes"]:
                raise ValueError("evidence changed during replay")
            for f in ("private.cu", "observed.json", "replay.json"):
                shutil.copyfile(folder / f, output / f)
            (output / "staged.py").write_text(ctx["staged"], encoding="utf-8")
            save(output / "attribution.json", result)
            save(
                output / "manifest.json",
                dict(
                    schema="targeted-evidence-v1", files=manifest(output), location=entry["hashes"]
                ),
            )
            return result
        except Exception as exc:
            invalid = folder / "invalid.json"
            reason = read(invalid)["reason"] if invalid.exists() else str(exc)
            status = "invalid_replay" if invalid.exists() else "execution_failed"
            if (folder / "stderr.log").exists():
                shutil.copyfile(folder / "stderr.log", output / "stderr.log")
            save(output / "failure.json", dict(status=status, reason=reason))
            raise RuntimeError(f"{status}: see {output}/failure.json and stderr.log") from exc


def verify(directory, data, locations):
    hashes = manifest(directory)
    receipt = read(directory / "manifest.json")
    files = {k: v for k, v in hashes.items() if k != "manifest.json"}
    if (
        receipt["schema"] != "targeted-evidence-v1"
        or receipt["files"] != files
        or set(files)
        != {"private.cu", "observed.json", "replay.json", "staged.py", "attribution.json"}
    ):
        raise ValueError("targeted replay manifest mismatch")
    matches = [i for i, loc in enumerate(locations) if loc["hashes"] == receipt["location"]]
    if len(matches) != 1:
        raise ValueError("supply the matching --location exactly once")
    (index,) = matches
    entry = locations[index]
    saved = read(directory / "attribution.json")
    ctx = context(data, entry, saved["coordinates"], saved["capacity"])
    if (
        read(directory / "replay.json")
        != dict(
            plan=ctx["plan"], target=ctx["target"], expected=ctx["expected"], token=saved["token"]
        )
        or (directory / "staged.py").read_text(encoding="utf-8") != ctx["staged"]
    ):
        raise ValueError("replay plan differs from original capture")
    check = derive(entry, ctx, saved["token"], read(directory / "observed.json"))
    if saved != check or manifest(directory) != hashes:
        raise ValueError("attribution differs from replay evidence")
    return index, dict(path=directory, hashes=hashes, result=check)
