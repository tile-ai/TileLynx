"""H200 end-to-end writeback attribution, including complete and partial capture."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    cases = (
        "copy",
        "nested",
        "atomic",
        "overlap",
        "repeat",
        "truncated",
        "branch",
        "dynamic",
        "inactive",
        "pipeline",
        "alias",
    )
    parser.add_argument("--case", action="append", choices=cases)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    source = ROOT / "examples/unified/writebacks.py"
    for case in args.case or cases:
        kind = "repeat" if case == "truncated" else case
        config = dict(
            schema=3,
            source=str(source),
            points=[],
            budget=2304 if case == "truncated" else 65536,
            writebacks=[dict(kernel=("copy" if kind == "alias" else kind) + "_main", buffer="C")],
        )
        if case == "copy":
            del config["points"]
        path = args.output / (case + ".json")
        path.write_text(json.dumps(config))
        capture = args.output / case
        command = [
            sys.executable,
            "-m",
            "tilelynx",
            "run",
            str(source),
            "--monitor",
            str(path),
            "--output",
            str(capture),
            "--",
            "--case",
            kind,
        ]
        proc = subprocess.run(command, capture_output=True, text=True, timeout=360)
        (args.output / (case + ".log")).write_text(proc.stdout + proc.stderr)
        if proc.returncode != (3 if case == "truncated" else 0):
            raise RuntimeError(f"{case} failed: {args.output / (case + '.log')}")
        from tilelynx.output_analysis.run import locate
        from tilelynx.runtime.unified_evidence import verify

        verify(capture)
        if case == "copy":
            report = args.output / "copy-report"
            subprocess.run(
                [sys.executable, "-m", "tilelynx", "report", str(capture), "--output", str(report)],
                check=True,
                timeout=120,
            )
            assert (report / "report.html").is_file()
        launch_results = []
        for launch in range(2):
            values = (
                [i + launch for i in range(63)] if kind not in {"atomic", "overlap"} else [0] * 63
            )
            index = 0 if kind in {"atomic", "overlap"} else 62
            if kind == "branch":
                values[56:] = [0] * 7
            if kind == "dynamic":
                n = 9 if launch == 0 else 5
                values[n * 7 :] = [0] * ((9 - n) * 7)
                index = n * 7 - 1
            if kind in {"atomic", "overlap"}:
                values[0] = 6 if kind == "atomic" else 7
            values[index] += 1
            ref = args.output / f"{case}-{launch}-ref.json"
            ref.write_text(json.dumps(dict(shape=[9, 7], dtype="int32", values=values)))
            output = args.output / f"{case}-{launch}-location"
            located = locate(capture, output, launch=launch, target="parameter:1", reference=ref)
            assert located["anomalies"] == 1, located
            attribution = located["preview"][0]["attribution"]
            expected = (
                "incomplete"
                if case in {"truncated", "inactive", "alias"}
                else "no_observed_writer"
                if kind == "branch"
                else "atomic_contributors"
                if kind == "atomic"
                else "multiple_ctas"
                if kind == "overlap"
                else "unique_cta"
            )
            assert attribution["status"] == expected, attribution
            if kind == "branch":
                assert attribution["ctas"] == [], attribution
            elif kind == "dynamic":
                assert attribution["ctas"] == [[(n - 1) // 4, 1, 0]], attribution
            elif kind in {"atomic", "overlap"}:
                assert len(attribution["ctas"]) == 6, attribution
            else:
                assert attribution["ctas"] == [[2, 1, 0]], attribution
            launch_results.append(
                dict(
                    launch=launch,
                    status=attribution["status"],
                    ctas=attribution["ctas"],
                    candidates=len(attribution["candidates"]),
                )
            )
        run = json.loads((capture / "run.json").read_text())
        assert run["numerical_status"] == "passed"
        results.append(dict(case=case, capture=run["status"], launches=launch_results))
        (args.output / "summary.json").write_text(json.dumps(results, indent=2))
        print(json.dumps(results[-1]), flush=True)


if __name__ == "__main__":
    main()
