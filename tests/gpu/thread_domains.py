"""Recheck a frozen TileOPs input observation with every source thread selected.

Run on a warp-specialized kernel, such as the fixed Conv1d case. This verifies
that compiler-added producer threads do not acquire data or end-record duties.
"""

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests/tileops"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--monitor", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=90)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    monitor = json.loads(args.monitor.read_text())
    if len(monitor["points"]) != 1 or monitor["points"][0].get("collective"):
        raise ValueError("Select one fixed input-element observation")
    monitor["points"][0].pop("thread", None)
    (output / "monitor.json").write_text(json.dumps(monitor, indent=2))
    command = [
        sys.executable,
        "-m",
        "tilelynx",
        "run",
        str(ROOT / "tests/tileops/driver.py"),
        "--source",
        monitor["source"],
        "--monitor",
        str(output / "monitor.json"),
        "--timeout",
        str(args.timeout),
        "--output",
        str(output / "capture"),
        "--",
        "--case",
        str(args.fixture.resolve()),
    ]
    with (output / "capture.log").open("w") as stream:
        process = subprocess.run(
            command,
            cwd=ROOT,
            stdout=stream,
            stderr=subprocess.STDOUT,
            timeout=2 * args.timeout + 60,
        )
    if process.returncode:
        result = dict(
            passed=False,
            returncode=process.returncode,
            phase="capture",
            log="capture.log",
            fixture=str(args.fixture.resolve()),
        )
        (output / "summary.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result))
        return 1
    from tilelynx.runtime.unified_evidence import verify

    verify(output / "capture")
    capture = output / "capture"
    from checks import check_capture

    bindings = json.loads((args.monitor.parent / "bindings.json").read_text())
    fidelity = check_capture(capture, bindings)
    execution = json.loads((capture / "instrumented/execution.json").read_text())
    records = [json.loads(line) for line in (capture / "records.jsonl").read_text().splitlines()]
    checks = []
    for launch in execution["launches"]:
        directory = capture / "instrumented/compiles" / str(launch["compile"])
        (point,) = json.loads((directory / "points.json").read_text())
        selected = [r for r in records if r["launch"] == launch["launch"]]
        if len(selected) != point["threads"] or {r["thread"] for r in selected} != set(
            range(point["threads"])
        ):
            raise AssertionError("All-source-thread observation missing, duplicated or enlarged")
        if len({r["bits"] for r in selected}) != 1:
            raise AssertionError("Threads disagree on the selected input element")
        cuda = (directory / "kernel.cu").read_text()
        bounds = [int(n) for n in re.findall(r"__launch_bounds__\((\d+)", cuda)]
        if not bounds or max(bounds) <= point["threads"]:
            raise AssertionError("Regression must exercise compiler-added threads")
        checks.append(
            dict(
                launch=launch["launch"],
                source_threads=point["threads"],
                cuda_launch_bounds=max(bounds),
                data_records=len(selected),
            )
        )
    references = {
        mode: json.loads((capture / mode / "reference.json").read_text())["passed"]
        for mode in ("baseline", "instrumented")
    }
    if not all(references.values()):
        raise AssertionError("Upstream numerical reference failed")
    result = dict(passed=True, launches=checks, references=references, capture_fidelity=fidelity)
    (output / "summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
