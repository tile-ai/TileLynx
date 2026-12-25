"""CUDA acceptance case for user-guided inspection of nonfinite values and casts."""

import argparse
import json
from pathlib import Path
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "examples/unified/nonfinite.py"
SPECIAL = {"NaN": "nan", "+Inf": "posinf", "-Inf": "neginf"}


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


# Independent expectations for this fixture, indexed by frontend thread.
# The branch through BF16 starts from the original input, not the FP16 result.
INPUT = [f32(1.0003), 100000, -100000, f32(1e-10), "NaN", "+Inf", "-Inf", 100000, f32(1.003)] + [
    2
] * 23
HALF = [1, "+Inf", "-Inf", 0, "NaN", "+Inf", "-Inf", "+Inf", 1 + 3 / 1024] + [2] * 23
BF16 = [1, 99840, -99840, 220 * 2**-41, "NaN", "+Inf", "-Inf", 99840, 1] + [2] * 23
PRODUCT = HALF.copy()
PRODUCT[7] = "NaN"

POINTS = {
    "fp16_in": ("float32", INPUT),
    "fp16_out": ("float16", HALF),
    "bf16_in": ("float32", INPUT),
    "bf16_out": ("bfloat16", BF16),
    "widen_in": ("float16", HALF),
    "widen_out": ("float32", HALF),
    "multiply_in": ("float32", HALF),
    "multiply_out": ("float32", PRODUCT),
}


def counts(values):
    return {key: values.count(token) for token, key in SPECIAL.items()}


def check_report(model):
    run = model["run"]
    assert run["status"] == "passed" and run["inputs_equal"] and run["outputs_bitwise_equal"]
    points = {p["id"]: p for p in model["points"]}
    assert len(model["points"]) == len(POINTS) and points.keys() == POINTS.keys()
    for name, (dtype, expected) in POINTS.items():
        p = points[name]
        assert p["coverage"]["capture_integrity"] == "complete" and p["dtype"] == dtype, name
        rows = sorted(p["values"], key=lambda r: r["thread"])
        assert [r["thread"] for r in rows] == list(range(32)), name
        for thread, row in enumerate(rows):
            assert row["launch"] == row["visit"] == 0 and row["block"] == [0, 0, 0], row
            assert row["actual"] == expected[thread], (
                name,
                thread,
                row["actual"],
                expected[thread],
            )
        assert p["summary"]["samples"] == 32
        assert all(p["summary"][k] == n for k, n in counts(expected).items()), name
    special = {s["id"]: s for s in model["special_points"]}
    assert special.keys() == POINTS.keys()
    for name, (_, expected) in POINTS.items():
        assert all(special[name][k] == n for k, n in counts(expected).items()), name

    casts = [op for op in model["operations"] if op["kind"] == "conversion"]
    assert len(casts) == 3
    for name, overflow, zeros, delta in [
        ("fp16", 3, 1, INPUT[0] - 1),
        ("bf16", 0, 0, 160),
        ("widen", 0, 0, 0),
    ]:
        source, target = points[name + "_in"], points[name + "_out"]
        (op,) = [c for c in casts if c["line"] == source["line"] == target["line"]]
        assert op["status"] == "observed" and op["samples"] == 32, op
        assert (op["input_dtype"], op["output_dtype"]) == (source["dtype"], target["dtype"])
        assert (op["finite_to_inf"], op["nonzero_to_zero"], op["max_abs_change"]) == (
            overflow,
            zeros,
            delta,
        ), name

    results = {
        entry["result"]["target"]["output_id"]: entry["result"] for entry in model["locations"]
    }
    assert len(results) == 2
    for output, values in [("output:0", PRODUCT), ("output:1", BF16)]:
        result = results[output]
        assert result["scan_complete"] and result["checked_elements"] == 32
        assert result["outcome"] == "nonfinite_found" and result["special_values"] == counts(values)
        expected = [([i], SPECIAL[v]) for i, v in enumerate(values) if v in SPECIAL]
        assert result["anomalies"] == len(expected)
        assert [(r["coordinates"], r["reason"]) for r in result["preview"]] == expected, output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    folder = parser.parse_args().output.resolve()
    folder.mkdir(parents=True, exist_ok=False)

    def invoke(name, *args, expected=0):
        command = [sys.executable, "-m", "tilelynx", *map(str, args)]
        log = folder / (name + ".log")
        with log.open("w", encoding="utf-8") as stream:
            proc = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=360)
        if proc.returncode != expected:
            raise RuntimeError(
                f"{name}: expected exit {expected}, got {proc.returncode}, see {log}"
            )

    capture, report = folder / "capture", folder / "report"
    invoke("run", "run", SOURCE, "--monitor", SOURCE.with_suffix(".json"), "--output", capture)
    locations = []
    for i, name in enumerate(("product", "bf16")):
        dest = folder / name
        # The nonfinite values are deliberate. Both full scans must find them.
        invoke(
            name,
            "locate",
            capture,
            "--launch",
            0,
            "--target",
            f"output:{i}",
            "--output",
            dest,
            expected=2,
        )
        locations.extend(["--location", dest])
    invoke("report", "report", capture, *locations, "--output", report)
    model = json.loads((report / "report.json").read_text(encoding="utf-8"))
    check_report(model)
    assert (report / "report.html").is_file()
    summary = dict(
        status="passed",
        run_id=model["run"]["run_id"],
        device=model["environment"]["device"],
        tilelang=model["environment"]["tilelang"],
        samples=model["numeric_summary"]["samples"],
        points=model["special_points"],
        report="report/report.html",
    )
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("Nonfinite and cast checks passed:", report / "report.html")


if __name__ == "__main__":
    main()
