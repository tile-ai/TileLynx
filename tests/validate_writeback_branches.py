"""CUDA regression for compile-time writeback exclusion and runtime branches."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from tilelynx.output_analysis.run import locate
from tilelynx.runtime.unified_evidence import verify


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).resolve().parent / "fixtures" / "writeback_branches.py"
    config = dict(
        schema=3,
        source=str(source),
        points=[],
        writebacks=[
            dict(kernel="static_main", buffer="C"),
            dict(kernel="runtime_main", buffer="C"),
        ],
    )
    monitor = args.output / "monitor.json"
    monitor.write_text(json.dumps(config))
    capture = args.output / "capture"
    command = [
        sys.executable,
        "-m",
        "tilelynx",
        "run",
        str(source),
        "--monitor",
        str(monitor),
        "--output",
        str(capture),
    ]
    proc = subprocess.run(command, capture_output=True, text=True, timeout=360)
    (args.output / "capture.log").write_text(proc.stdout + proc.stderr)
    assert proc.returncode == 0, args.output / "capture.log"
    verify(capture)
    run = json.loads((capture / "run.json").read_text())
    assert run["status"] == "passed" and run["numerical_status"] == "passed", run
    assert run["inputs_equal"] and run["outputs_bitwise_equal"], run
    sites = json.loads((capture / "writebacks.json").read_text())["points"]
    reference = args.output / "reference.json"
    reference.write_text(json.dumps(dict(shape=[1], dtype="int32", values=[4])))
    results = []
    for launch in range(3):
        points = [p for p in sites if p["launch"] == launch]
        assert len(points) == 2, points
        excluded = [p for p in points if "excluded_branch" in p]
        if launch < 2:
            assert len(excluded) == 1, points
            assert excluded[0]["excluded_branch"]["built_arm"] == 1 - launch, excluded
            assert excluded[0]["excluded_branch"]["point_arm"] == launch, excluded
            assert sum(p["bound"] for p in points) == 1, points
        else:
            assert not excluded and all(p["bound"] for p in points), points
        located = locate(
            capture,
            args.output / f"location-{launch}",
            launch=launch,
            target="parameter:0",
            reference=reference,
        )
        assert located["anomalies"] == 1, located
        attribution = located["preview"][0]["attribution"]
        assert attribution["coverage"] == "complete", attribution
        assert attribution["status"] == "atomic_contributors", attribution
        assert attribution["ctas"] == [[0, 0, 0], [1, 0, 0], [2, 0, 0]], attribution
        results.append(dict(launch=launch, excluded=len(excluded), attribution=attribution))
    (args.output / "summary.json").write_text(json.dumps(results, indent=2))
    print("Passed both compile-time choices and runtime branches; outputs are bitwise equal.")


if __name__ == "__main__":
    main()
