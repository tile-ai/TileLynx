"""Render the fixed workload catalog as Markdown without importing TileOPs."""

import argparse
import json
from pathlib import Path


def markdown(catalog):
    rows = [
        "# Fixed TileOPs workloads",
        "",
        f"TileOPs `{catalog['tileops_revision']}`, seed `{catalog['seed']}`.",
        "",
        "| Op / case ID | Workload / row | Dtype selection | Op source | Registered kernel sources |",
        "| --- | --- | --- | --- | --- |",
    ]
    for case in catalog["cases"]:
        types = ", ".join(f"{k}={v}" for k, v in case["dtype_case"].items()) or "declared default"
        kernels = "<br>".join(f"`{path}`" for path in case["kernel_sources"])
        rows.append(
            f"| {case['op']}<br>`{case['id']}` | `{case['workload']}` / "
            f"{case['row_index']} | {types} | `{case['op_source']}` | {kernels} |"
        )
    return "\n".join(rows) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    source = Path(__file__).parent / "cases/repository.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(markdown(json.loads(source.read_text(encoding="utf-8"))))
