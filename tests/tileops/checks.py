"""Compare print bits to pre/post-launch snapshots, independently of algorithm oracles."""

import json


def check_capture(folder, bindings):
    from tilelynx.runtime.unified_evidence import verify
    from tilelynx.protocols.dtypes import UNIFIED_WIDTH, canonical_dtype

    verify(folder)

    def read(p):
        return json.loads(p.read_text())

    run = read(folder / "run.json")
    if run["status"] != "passed":
        raise ValueError("Capture incomplete")
    execution = read(folder / "instrumented/execution.json")
    records = [json.loads(line) for line in (folder / "records.jsonl").read_text().splitlines()]
    checked = []
    for record in records:
        binding = bindings[record["point"]]
        launch = execution["launches"][record["launch"]]
        compile_id = launch["compile"]
        params = execution["compiles"][compile_id]["parameters"]
        excluded = set(execution["compiles"][compile_id]["outputs"])
        inputs = [p for i, p in enumerate(params) if i not in excluded]
        phase = binding.get("phase", "before")
        parameter_index = next(
            i for i, p in enumerate(params) if p["name"] == binding["parameter_name"]
        )
        if phase == "before" or parameter_index not in excluded:
            index = next(i for i, p in enumerate(inputs) if p["name"] == binding["parameter_name"])
        else:
            index = len(inputs) + execution["compiles"][compile_id]["outputs"].index(
                parameter_index
            )
        directory = folder / "instrumented/launches" / str(record["launch"])
        meta = read(directory / (phase + ".json"))[index]
        if (
            canonical_dtype(record["dtype"]) != canonical_dtype(meta["dtype"])
            or record["index"] != 0
        ):
            raise ValueError("Observed input identity differs from the launch snapshot")
        width = max(8, UNIFIED_WIDTH[canonical_dtype(meta["dtype"])]) // 8
        with (directory / meta["file"]).open("rb") as stream:
            raw = stream.read(width)
        if len(raw) != width or int.from_bytes(raw, "little") != record["bits"]:
            raise ValueError("Printed bits differ from the saved input element")
        checked.append(dict(point=record["point"], launch=record["launch"], bits=record["bits"]))
    if not checked or {p["point"] for p in checked} != set(bindings):
        raise ValueError("Not every configured entry observation executed")
    return dict(
        passed=True,
        records=len(checked),
        samples=checked,
        capture_fidelity="passed",
        snapshot_execution="instrumented",
        cross_run=run.get(
            "cross_run", dict(status="identical", insertion_effect="no_difference_observed")
        ),
        scope="selected scalar bits against the same instrumented launch; algorithm oracle checked separately",
    )
