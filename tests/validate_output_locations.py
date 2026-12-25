"""Exercise the offline CLI on six existing, independently verified GPU captures.

References here deliberately derive from saved outputs to test the locator, not
to re-establish kernel numerical correctness. One reference element is perturbed.
"""

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

from tilelynx.numerics import coordinates, json_number
from tilelynx.output_analysis.targets import catalog, select
from tilelynx.output_analysis.tensors import snapshot, elements


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--captures", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    checks = []
    for case in ("shared", "tma", "fragment", "padding", "gemm", "pipeline"):
        capture = args.captures / case
        folder = args.output / case
        folder.mkdir()

        def cli(extra, code):
            result = subprocess.run(
                [sys.executable, "-m", "tilelynx", "locate", str(capture), "--launch", "0", *extra],
                capture_output=True,
                text=True,
            )
            assert result.returncode == code, (case, result.stdout, result.stderr)
            return json.loads(result.stdout)

        listing = cli(["--list-targets"], 0)
        assert listing["targets"] == catalog(capture, 0)
        selected = select(listing["targets"], "output:0")
        actual = snapshot(capture, selected)
        values = [v for _, v, _ in elements(actual)]
        assert values and all(math.isfinite(v) for v in values)
        healthy = cli(["--target", "output:0", "--output", str(folder / "nonfinite")], 0)
        assert healthy["outcome"] == "no_nonfinite_found" and healthy["elements"] == len(values)
        expected = dict(
            shape=actual["shape"], dtype=actual["dtype"], values=[json_number(v) for v in values]
        )
        reference = folder / "expected.json"
        reference.write_text(json.dumps(expected))
        exact = cli(
            [
                "--target",
                selected["id"],
                "--reference",
                str(reference),
                "--output",
                str(folder / "exact"),
            ],
            0,
        )
        assert exact["outcome"] == "matched"
        expected["values"][-1] += 1
        reference.write_text(json.dumps(expected))
        bad = cli(
            [
                "--target",
                "output:0",
                "--reference",
                str(reference),
                "--output",
                str(folder / "mismatch"),
            ],
            2,
        )
        rows = [
            json.loads(line) for line in (folder / "mismatch/errors.jsonl").read_text().splitlines()
        ]
        assert bad["anomalies"] == len(rows) == 1
        assert rows[0]["coordinates"] == coordinates(len(values) - 1, actual["shape"])
        assert rows[0]["parameter"] == selected["parameter"] and rows[0]["launch"] == 0
        checks.append(
            dict(
                case=case,
                elements=len(values),
                error_coordinates=rows[0]["coordinates"],
                passed=True,
            )
        )
    (args.output / "summary.json").write_text(json.dumps(checks, indent=2))
    print(json.dumps(checks))


if __name__ == "__main__":
    main()
