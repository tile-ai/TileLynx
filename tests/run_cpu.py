"""Discover CPU suites and run each in isolation, without a visible GPU."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--timeout", type=int, default=180, help="Seconds per suite")
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    folder = Path(args.output).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONIOENCODING="utf-8")
    results = []
    # GPU/browser integration entry points use validate_* or browser_* names.
    files = sorted((ROOT / "tests").glob("test_*.py"))
    files += sorted((ROOT / "tests/reporting").glob("test_*.py"))
    for file in files:
        command = [
            sys.executable,
            "-m",
            "unittest",
            "discover",
            "-s",
            str(file.parent),
            "-p",
            file.name,
            "-v",
        ]
        try:
            run = subprocess.run(
                command,
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=args.timeout,
            )
            log, code = run.stdout + run.stderr, run.returncode
        except subprocess.TimeoutExpired as exc:

            def decode(value):
                return value.decode("utf-8", "replace") if isinstance(value, bytes) else value or ""

            log, code = decode(exc.stdout) + decode(exc.stderr) + "\nSuite timed out\n", 124
        match = re.search(r"Ran (\d+) tests?", log)
        count = int(match[1]) if match else 0
        passed = code == 0 and count > 0 and "skipped" not in log
        suite = file.relative_to(ROOT).as_posix()
        (folder / (suite.replace("/", "__") + ".log")).write_text(log, encoding="utf-8")
        results.append(
            dict(suite=suite, command=command, returncode=code, tests=count, passed=passed)
        )
        (folder / "summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        if not passed:
            print(log, file=sys.stderr)
        print(json.dumps(results[-1]), flush=True)
    return int(not results or any(not item["passed"] for item in results))


if __name__ == "__main__":
    raise SystemExit(main())
