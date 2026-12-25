"""H200 layout acceptance: independent coordinate oracle and code invariance."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    source = ROOT / "examples/unified/layouts.py"
    lines = source.read_text().splitlines()

    def line(text):
        return next(i for i, v in enumerate(lines, 1) if text in v)

    points = [
        dict(
            id="shared",
            line=line("T.copy(shared, frag)"),
            when="before",
            mode="access",
            buffer="shared",
            block=[0, 0, 0],
            loops=[],
            thread=0,
        ),
        dict(
            id="fragment",
            line=line("T.copy(frag, y)"),
            when="before",
            buffer="frag",
            block=[0, 0, 0],
            loops=[],
            collective=dict(ready=True),
        ),
    ]
    config = output / "monitor.json"
    config.write_text(json.dumps(dict(schema=3, source=str(source), points=points)))
    summary = []
    for kind in ("identity", "padding", "swizzle"):
        for enabled in (False, True):
            destination = output / (kind + ("-layout" if enabled else "-plain"))
            command = [
                sys.executable,
                "-m",
                "tilelynx",
                "run",
                str(source),
                "--monitor",
                str(config),
                "--output",
                str(destination),
                "--sanitizer",
                "racecheck",
            ]
            if enabled:
                command += ["--layout"]
            subprocess.run(
                [*command, "--", "--kind", kind], check=True, stdout=subprocess.PIPE, text=True
            )
        folder = output / (kind + "-layout")
        from tilelynx.reporting.render import generate

        generate(folder, output / (kind + "-report"))
        model = json.loads((output / (kind + "-report/report.json")).read_text())
        point = next(p for p in model["points"] if p["id"] == "shared")
        assert point["layout_link"]["status"] == "linked", point["layout_link"]
        cells = point["layout_requests"][0]["cells"]
        assert len(cells) == 128

        def expected(i, j):
            return (
                [i, j + i]
                if kind == "padding"
                else [i, j ^ (i % 4)]
                if kind == "swizzle"
                else [i, j]
            )

        assert all(c["storage"] == expected(*c["logical"]) for c in cells)
        fragment = next(p for p in model["points"] if p["id"] == "fragment")
        assert fragment["layout_link"]["status"] == "linked", fragment["layout_link"]
        for mode in ("baseline", "instrumented"):
            compiled = folder / mode / "compiles/0"
            plain = output / (kind + "-plain") / mode / "compiles/0"
            assert (compiled / "kernel.cu").read_bytes() == (plain / "kernel.cu").read_bytes()
            manifest = json.loads((compiled / "layout/manifest.json").read_text())
            assert manifest["status"] == "captured"
            assert any(
                e["kind"] == "fragment" and e["plot_status"] == "available"
                for e in manifest["layouts"]
            )
            assert any(
                e["kind"] == "shared" and e["plot_status"] == "available"
                for e in manifest["layouts"]
            )
        summary.append(dict(case=kind, coordinates=128, cuda_unchanged=True, racecheck=True))
    if args.extended:
        source = ROOT / "examples/unified/layout_gemm.py"
        lines = source.read_text().splitlines()
        points = [
            dict(
                id="shared",
                line=line("T.copy(a, a_shared)"),
                when="before",
                mode="access",
                buffer="a_shared",
                block=[0, 0, 0],
                loops=[],
                thread=0,
            ),
            dict(
                id="fragment",
                line=line("T.copy(accum, c)"),
                when="before",
                buffer="accum",
                block=[0, 0, 0],
                loops=[],
                collective=dict(ready=True),
                region=[[0, 4, 1], [0, 4, 1]],
            ),
        ]
        config = output / "gemm.json"
        config.write_text(json.dumps(dict(schema=3, source=str(source), points=points)))
        for enabled in (False, True):
            destination = output / ("gemm-layout" if enabled else "gemm-plain")
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "tilelynx",
                    "run",
                    str(source),
                    "--monitor",
                    str(config),
                    "--output",
                    str(destination),
                    "--sanitizer",
                    "racecheck",
                    *(["--layout"] if enabled else []),
                ],
                check=True,
                stdout=subprocess.PIPE,
                text=True,
            )
        generate(output / "gemm-layout", output / "gemm-report")
        model = json.loads((output / "gemm-report/report.json").read_text())
        assert all(p["layout_link"]["status"] == "linked" for p in model["points"])
        for mode in ("baseline", "instrumented"):
            assert (output / "gemm-layout" / mode / "compiles/0/kernel.cu").read_bytes() == (
                output / "gemm-plain" / mode / "compiles/0/kernel.cu"
            ).read_bytes()
        summary.append(dict(case="gemm", cuda_unchanged=True, racecheck=True))
        from validate_access_contexts import configuration, verify

        config = output / "pipeline.json"
        config.write_text(json.dumps(configuration("copy", True)))
        subprocess.run(
            [
                sys.executable,
                "-m",
                "tilelynx",
                "run",
                str(ROOT / "examples/unified/pipeline_copy.py"),
                "--monitor",
                str(config),
                "--output",
                str(output / "pipeline-layout"),
                "--layout",
                "--sanitizer",
                "racecheck",
            ],
            check=True,
            stdout=subprocess.PIPE,
            text=True,
        )
        requests = verify(output / "pipeline-layout", "copy", True)
        generate(output / "pipeline-layout", output / "pipeline-report")
        model = json.loads((output / "pipeline-report/report.json").read_text())
        links = {p["id"]: p["layout_link"]["status"] for p in model["points"]}
        summary.append(dict(case="pipeline", requests=requests, links=links, racecheck=True))
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
