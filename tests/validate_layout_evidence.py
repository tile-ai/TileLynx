"""Offline checks against a successful layout capture, including corruption."""

import argparse
import json
from pathlib import Path
import shutil
import tempfile

from tilelynx.runtime.unified_evidence import verify
from tilelynx.reporting.render import generate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("capture")
    args = parser.parse_args()
    capture = Path(args.capture)
    sanitizer = json.loads((capture / "run.json").read_text())["sanitizer"]
    verify(capture, sanitizer)
    with tempfile.TemporaryDirectory() as temp:
        copied = Path(temp) / "capture"
        shutil.copytree(capture, copied)
        directory = copied / "instrumented/compiles/0/layout"
        for filename in (
            "manifest.json",
            "inferred-0.json",
            next(p.name for p in directory.glob("layout-*")),
        ):
            path = directory / filename
            original = path.read_bytes()
            try:
                path.write_bytes(original + b" ")
                try:
                    verify(copied, sanitizer)
                except ValueError:
                    pass
                else:
                    raise AssertionError(f"corrupt layout evidence accepted: {filename}")
            finally:
                path.write_bytes(original)
        generate(copied, Path(temp) / "report")
        model = json.loads((Path(temp) / "report/report.json").read_text(encoding="utf-8"))
        assert any(p.get("layout_link", {}).get("status") == "linked" for p in model["points"])
    print(json.dumps(dict(status="passed", corrupted_artifacts_rejected=3, offline_report=True)))


if __name__ == "__main__":
    main()
