"""Real upstream operators, with the existing independent CPU references."""

import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tileops", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--sanitizer", choices=("racecheck", "synccheck"))
    args = parser.parse_args()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    nested = ROOT / "examples/tileops/nested"
    cfg_module = module(nested / "configure.py", "fixture_config")
    jobs = []
    provider = (nested / "reference.py").read_text()
    for case in ("pool", "indices", "rope", "softmax"):
        config = cfg_module.config(args.tileops, case)
        jobs.append(
            (case, config, nested / "run.py", ["--tileops", args.tileops, "--case", case], provider)
        )
    sys.path.insert(0, str(ROOT / "examples/tileops"))
    capture = module(ROOT / "examples/tileops/capture.py", "capture_fixture")
    from common import cases

    case = next(c for c in cases() if c["id"] == "rms-n257-float16")
    cfg = capture.configuration(case, Path(args.tileops))
    rms_provider = (
        "import sys\nsys.path.insert(0, "
        + repr(str(ROOT / "examples/tileops"))
        + ")\nfrom capture_reference import reference_case\n"
    )
    rms_provider += (
        f"def reference(inputs, points):\n    return reference_case(inputs, points, {case!r})\n"
    )
    jobs.append(
        (
            "rms",
            cfg,
            ROOT / "examples/tileops/rms_norm/run.py",
            [
                "--tileops",
                args.tileops,
                "--case",
                case["id"],
                "--output",
                str(output / "rms-driver"),
            ],
            rms_provider,
        )
    )
    results = []
    for case, cfg, driver, flags, code in jobs:
        config_path, reference = output / (case + ".json"), output / (case + "-reference.py")
        config_path.write_text(json.dumps(cfg))
        reference.write_text(code)
        command = [
            sys.executable,
            "-m",
            "tilelynx",
            "run",
            str(driver),
            "--monitor",
            str(config_path),
            "--output",
            str(output / case),
        ]
        if args.sanitizer:
            command += ["--sanitizer", args.sanitizer]
        commands = [
            command + ["--", *flags],
            [
                sys.executable,
                "-m",
                "tilelynx",
                "analyze",
                str(output / case),
                "--reference",
                str(reference),
                "--output",
                str(output / (case + "-analysis")),
            ],
        ]
        codes = []
        for i, cmd in enumerate(commands):
            with (output / f"{case}-{i}.log").open("w") as stream:
                codes.append(
                    subprocess.run(
                        cmd, stdout=stream, stderr=subprocess.STDOUT, timeout=600
                    ).returncode
                )
            if codes[-1]:
                break
        result = dict(case=case, passed=codes == [0, 0], returncodes=codes)
        results.append(result)
        print(json.dumps(result), flush=True)
        (output / "summary.json").write_text(json.dumps(results, indent=2))
    return int(any(not r["passed"] for r in results))


if __name__ == "__main__":
    raise SystemExit(main())
