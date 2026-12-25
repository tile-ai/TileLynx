"""CUDA regression for numerical verdicts across multiple check_output calls."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from tilelynx.runtime.unified_evidence import verify


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    root = parser.parse_args().output.resolve()
    root.mkdir(parents=True)
    source = Path(__file__).resolve().parent / "fixtures" / "multiple_outputs.py"
    line = source.read_text().splitlines().index("        value = x[tx]") + 1
    point = dict(id="sample", line=line, when="after", buffer="value", block=[0, 0, 0], loops=[])
    monitor = root / "monitor.json"
    monitor.write_text(json.dumps(dict(schema=3, source=str(source), points=[point])))
    for case, counts in [("first", [32, 0]), ("last", [0, 32]), ("clean", [0, 0])]:
        capture = root / case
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
            "--",
            case,
        ]
        log = root / f"{case}.log"
        with log.open("w") as stream:
            proc = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=360)
        assert proc.returncode == (2 if any(counts) else 0), log
        verify(capture)
        run = json.loads((capture / "run.json").read_text())
        assert run["status"] == "passed" and run["inputs_equal"] and run["outputs_bitwise_equal"], (
            run
        )
        assert run["numerical_status"] == ("failed" if any(counts) else "passed"), run
        for mode in ("baseline", "instrumented"):
            ref = json.loads((capture / mode / "reference.json").read_text())
            assert ref["passed"] is (not any(counts)) and ref["mismatches"] == sum(counts), ref
            assert [c["mismatches"] for c in ref["checks"]] == counts, ref
            assert [c["actual_dtype"] for c in ref["checks"]] == ["float32", "int32"], ref
        print(case, run["run_id"], run["numerical_status"], counts)


if __name__ == "__main__":
    main()
