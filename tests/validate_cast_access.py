"""CUDA regression for cast-wrapped source reads and their original memory operands."""

from collections import Counter
import argparse
import json
from pathlib import Path
import subprocess
import sys

from tilelynx.runtime.unified_evidence import verify


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).resolve().parent / "fixtures" / "cast_access.py"
    lines = source.read_text().splitlines()
    points = []
    for name, buffer in [
        ("promoted", "x"),
        ("masked_cast", "x"),
        ("identity", "z"),
        ("narrowed", "z"),
        ("nested", "z"),
    ]:
        line = next(i for i, text in enumerate(lines, 1) if text.strip().startswith(name + " ="))
        points.append(
            dict(
                id=name,
                line=line,
                when="before",
                mode="access",
                operation="read",
                buffer=buffer,
                block=[0, 0, 0],
                loops=[],
            )
        )
    monitor = args.output / "monitor.json"
    monitor.write_text(json.dumps(dict(schema=3, source=str(source), points=points)))
    capture = args.output / "capture"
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
    ]
    proc = subprocess.run(command, capture_output=True, text=True, timeout=300)
    (args.output / "capture.log").write_text(proc.stdout + proc.stderr)
    assert proc.returncode == 0, args.output / "capture.log"
    verify(capture)
    run = json.loads((capture / "run.json").read_text())
    assert run["status"] == "passed" and run["numerical_status"] == "passed", run
    assert run["inputs_equal"] and run["outputs_bitwise_equal"], run
    rows = [json.loads(line) for line in (capture / "accesses.jsonl").read_text().splitlines()]
    assert len(rows) == 275, len(rows)
    for point in points:
        selected = [r for r in rows if r["point"] == point["id"]]
        masked = point["buffer"] == "x"
        expected = [
            (tx, k, k * 32 + tx) for tx in range(32) for k in range(2) if masked or k * 32 + tx < 49
        ]
        assert (
            sorted((r["thread"], r["coordinates"][0], r["origin"][0]) for r in selected) == expected
        )
        for row in selected:
            index = row["origin"][0]
            assert row["active"] == (index < 49)
            assert row["status"] == ("in_bounds" if index < 49 else "masked")
            assert row["dtype"] == ("float16" if masked else "float32")
            assert row["shape"] == [49] and row["stride"] == [1] and row["extent"] == [1]
            assert row["derived_byte_offset"] == index * (2 if masked else 4)
    # The observation must preserve source loads and the casts that consume them.
    import tilelang  # noqa: F401 - register the bundled TVM before importing tvm
    import tvm
    from tvm import tirx

    inventories = []
    for mode in ("baseline", "instrumented"):
        frontend = tvm.ir.load_json((capture / mode / "compiles/0/frontend.json").read_text())
        counts = Counter()

        def inspect(node):
            if isinstance(node, tirx.BufferLoad) and node.buffer.name in {"x", "z"}:
                counts[("load", node.buffer.name, str(node.dtype))] += 1
            if isinstance(node, tirx.Cast):
                sources = []

                def find_load(expr):
                    if isinstance(expr, tirx.BufferLoad) and expr.buffer.name in {"x", "z"}:
                        sources.append(expr.buffer.name)

                tirx.stmt_functor.post_order_visit(node.value, find_load)
                if sources:
                    counts[("cast", tuple(sources), str(node.dtype))] += 1

        tirx.stmt_functor.post_order_visit(frontend.body, inspect)
        inventories.append(counts)
    assert inventories[0] == inventories[1] and inventories[0], inventories
    summary = dict(
        requests=len(rows),
        inputs_equal=True,
        outputs_bitwise_equal=True,
        source_loads_and_casts_equal=True,
        numerical_status=run["numerical_status"],
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
