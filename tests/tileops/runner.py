"""Manifest -> real Op invocation -> discovered kernel -> TileLynx -> file coverage."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from inventory import implementation_hashes, attach, git, inventory, save, sha
from manifest_workloads import prepare
from discovery import executed_files
from coverage import summarize
from scenarios import rms_norm

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def command(argv, folder, name, env):
    save(folder / (name + "-command.json"), argv)
    with (folder / (name + ".log")).open("w") as stream:
        result = subprocess.run(
            argv, env=env, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, timeout=600
        )
    if result.returncode:
        raise RuntimeError(f"{name} exited {result.returncode}; see {folder / (name + '.log')}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tileops", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=20261118)
    args = p.parse_args()
    upstream = attach(args.tileops)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    files = inventory(upstream)
    save(output / "inventory.json", files)
    spec = prepare(upstream, output, rms_norm.OP, rms_norm.WORKLOAD, rms_norm.DTYPE_CASE, args.seed)
    # Record the exact local test/product implementation, including uncommitted work.
    save(
        output / "implementation.json",
        implementation_hashes(),
    )
    env = dict(os.environ, TILELANG_DISABLE_CACHE="1", PYTHONHASHSEED="0")
    driver = [sys.executable, str(HERE / "driver.py"), "--case", str(output / "case.json")]
    executed, checked = [], []
    result = dict(
        status="failed",
        op=spec["op"],
        case_id=spec["case_id"],
        tileops_revision=spec["tileops_revision"],
        target="builtin",
    )
    try:
        command(driver + ["--discover"], output, "discover", env)
        execution = json.loads((output / "discovery/execution.json").read_text())
        executed = executed_files(execution)
        # First scenario deliberately requires exactly one actual kernel source.
        if len(executed) != 1:
            raise ValueError("This first scenario requires a single executed kernel file")
        checked = executed[:]
        source = upstream / checked[0]
        cfg = rms_norm.monitor(source)
        save(output / "monitor.json", cfg)
        command(
            [
                sys.executable,
                "-m",
                "tilelynx",
                "run",
                str(HERE / "driver.py"),
                "--source",
                str(source),
                "--monitor",
                str(output / "monitor.json"),
                "--output",
                str(output / "capture"),
                "--",
                "--case",
                str(output / "case.json"),
            ],
            output,
            "capture",
            env,
        )
        eps = spec["row"].get("eps")
        if eps is None:
            import torch

            eps = torch.finfo(torch.float32).eps
        provider = (
            "import sys\nsys.path.insert(0, " + repr(str(HERE)) + ")\n"
            "from scenarios.rms_norm import reference as oracle\n"
            "def reference(inputs, points):\n    return oracle(inputs, points, " + repr(eps) + ")\n"
        )
        (output / "reference.py").write_text(provider)
        command(
            [
                sys.executable,
                "-m",
                "tilelynx",
                "analyze",
                str(output / "capture"),
                "--reference",
                str(output / "reference.py"),
                "--output",
                str(output / "analysis"),
            ],
            output,
            "analyze",
            env,
        )
        analysis = json.loads((output / "analysis/analysis.json").read_text())
        capture = json.loads((output / "capture/run.json").read_text())
        if (
            analysis["matched"] is not True
            or capture["status"] != "passed"
            or capture["numerical_status"] != "passed"
        ):
            raise ValueError("Incomplete capture or unsuccessful numeric checks")
        captured_execution = json.loads(
            (output / "capture/instrumented/execution.json").read_text()
        )
        if len(captured_execution["launches"]) != len(execution["launches"]):
            raise ValueError("Discovery and capture executed different numbers of launches")
        if git(upstream, "rev-parse", "HEAD") != spec["tileops_revision"] or git(
            upstream, "status", "--porcelain"
        ):
            raise ValueError("Upstream checkout changed during acceptance")
        if sha(output / "inputs.pt") != spec["input_sha256"]:
            raise ValueError("Saved inputs changed during acceptance")
        command(
            [
                sys.executable,
                "-m",
                "tilelynx",
                "report",
                str(output / "capture"),
                "--analysis",
                str(output / "analysis"),
                "--output",
                str(output / "report"),
            ],
            output,
            "report",
            env,
        )
        result.update(
            status="passed",
            checks=dict(
                discovery_reference=True,
                capture_complete=True,
                baseline_instrumented_equal=capture["inputs_equal"]
                and capture["outputs_bitwise_equal"],
                cross_run=capture.get("cross_run"),
                intermediate_reference=True,
                output_reference=True,
                report_generated=True,
            ),
            records=capture["records"],
        )
        if not result["checks"]["baseline_instrumented_equal"]:
            result["status"] = "comparison_review_required"
    except Exception as exc:
        result["error"] = str(exc)
    result.update(summarize(files, executed, checked, result["status"] == "passed"))
    save(output / "coverage.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "files"}), flush=True)
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
