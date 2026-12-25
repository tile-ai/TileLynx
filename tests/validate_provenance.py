"""Run real CLI capture/report and verify per-operation checkpoint evidence."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--case",
        action="append",
        choices=("shared", "tma", "fragment", "padding", "gemm", "pipeline"),
    )
    parser.add_argument("--compare-plain", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    for case in args.case or ("shared", "tma", "fragment", "padding", "gemm", "pipeline"):
        path = (
            ROOT
            / "examples/unified"
            / (
                "layouts.py"
                if case == "padding"
                else "layout_gemm.py"
                if case == "gemm"
                else "pipeline_copy.py"
                if case == "pipeline"
                else "provenance.py"
            )
        )
        lines = path.read_text().splitlines()

        def line(text):
            return next(i for i, s in enumerate(lines, 1) if text in s)

        if case in ("shared", "tma", "fragment"):
            points = [
                dict(
                    id=pid,
                    line=line(text),
                    when="after",
                    buffer="x",
                    block=[0, 0, 0],
                    loops=[],
                    collective=dict(ready=True),
                )
                for pid, text in (("copy_A", "T.copy(a, x"), ("copy_B", "T.copy(b, x"))
            ]
        elif case == "gemm":
            points = [
                dict(
                    id="gemm",
                    line=line("T.gemm("),
                    when="after",
                    buffer="accum",
                    block=[0, 0, 0],
                    loops=[],
                    collective=dict(ready=True),
                    region=[[0, 4, 1], [0, 4, 1]],
                )
            ]
        elif case == "pipeline":
            points = [
                dict(
                    id="pipeline",
                    line=line("T.copy(shared, fragment)"),
                    when="before",
                    mode="access",
                    buffer="shared",
                    block=[0, 0, 0],
                    thread=0,
                    loops=[dict(line=line("for k in T.Pipelined"), iteration=1)],
                )
            ]
        else:
            points = [
                dict(
                    id="fragment",
                    line=line("T.copy(frag, y)"),
                    when="before",
                    buffer="frag",
                    block=[0, 0, 0],
                    loops=[],
                    collective=dict(ready=True),
                )
            ]
        config = args.output / (case + ".json")
        config.write_text(json.dumps(dict(schema=3, source=str(path), points=points)))
        destination = args.output / case
        command = [
            sys.executable,
            "-m",
            "tilelynx",
            "run",
            str(path),
            "--monitor",
            str(config),
            "--output",
            str(destination),
            "--ir-provenance",
        ]
        if case in ("padding", "gemm"):
            command += ["--layout"]
        if case in ("shared", "tma", "fragment", "padding"):
            command += ["--", "--kind", case]
        process = subprocess.run(command, capture_output=True, text=True)
        (args.output / (case + ".log")).write_text(process.stdout + process.stderr)
        if process.returncode:
            raise RuntimeError(f"{case}: see {args.output / (case + '.log')}")
        if args.compare_plain:
            plain = args.output / (case + "-plain")
            plain_command = [v for v in command if v != "--ir-provenance"]
            plain_command[plain_command.index("--output") + 1] = str(plain)
            check = subprocess.run(plain_command, capture_output=True, text=True)
            (args.output / (case + "-plain.log")).write_text(check.stdout + check.stderr)
            if check.returncode:
                raise RuntimeError(f"{case}: plain capture failed")
            for mode in ("baseline", "instrumented"):
                for path_after in (destination / mode / "launches").glob("*/after.json"):
                    relative = path_after.relative_to(destination)
                    assert json.loads(path_after.read_text()) == json.loads(
                        (plain / relative).read_text()
                    ), "Provenance changed output bytes/metadata"
        from tilelynx.reporting.render import generate

        report = args.output / (case + "-report")
        generate(destination, report)
        model = json.loads((report / "report.json").read_text())
        modes = []
        for compiled in model["compiler"]:
            m = compiled["provenance"]
            assert m["status"] == "captured"
            if m.get("backend") == "native_span":
                expected = {
                    "shared": (2, 2, 2),
                    "tma": (2, 2, 2),
                    "fragment": (2, 2, 2),
                    "padding": (3, 3, 3),
                    "gemm": (5, 4, 4),
                    "pipeline": (2, 2, 2),
                }[case]
                actual = tuple(
                    sum(bool(o["stages"][s]["fragments"]) for o in m["operations"])
                    for s in ("tile", "expanded", "device")
                )
                assert actual == expected, (case, compiled["mode"], actual)
                assert not any(
                    marker in text
                    for text in m["snapshots"].values()
                    for marker in ("tldbg_source_id", "tldbg.source_op", "tldbg-source://")
                )
            assert any(op["stages"]["tile"]["status"] == "linked" for op in m["operations"])
            assert any(op["stages"]["expanded"]["status"] == "linked" for op in m["operations"])
            if case in ("shared", "tma", "fragment"):
                copies = [op for op in m["operations"] if op["kind"] == "copy"]
                assert len(copies) == 2
                assert all(op["stages"]["device"]["fragments"] for op in copies), copies
                if case == "tma":
                    assert "tma_load" in compiled["cuda"]
                if compiled["mode"] == "instrumented":
                    assert {o["point"] for o in m["observations"]} == {"copy_A", "copy_B"}
            if case == "padding" and compiled["mode"] == "instrumented":
                assert compiled["layouts"]["point_links"]["fragment"]["status"] == "linked"
            modes.append(
                dict(
                    mode=compiled["mode"],
                    operations=len(m["operations"]),
                    backend=m.get("backend", "legacy_markers"),
                    linked={
                        stage: sum(bool(o["stages"][stage]["fragments"]) for o in m["operations"])
                        for stage in ("tile", "expanded", "device")
                    },
                )
            )
        results.append(
            dict(case=case, numerical_status=model["run"]["numerical_status"], compiles=modes)
        )
        assert model["run"]["numerical_status"] == "passed"
        (args.output / "summary.json").write_text(json.dumps(results, indent=2))
        print(json.dumps(results[-1]), flush=True)


if __name__ == "__main__":
    main()
