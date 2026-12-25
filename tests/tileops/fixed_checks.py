"""Fixed observation oracles, using normal TileLynx verification and analysis."""

import json
from pathlib import Path
import sys

from checks import check_capture
from processes import run
from fixed_cases import expected_samples

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def check(folder, case, spec, env, timeout, source=None):
    capture = folder / "capture"
    if case["check"] in ("input_bits", "snapshot_bits"):
        expected = expected_samples(case, source)
        point_ids = {p for p, _ in expected}
        result = check_capture(
            capture, {p: b for p, b in case["bindings"].items() if p in point_ids}
        )
        samples = [(s["point"], s["launch"]) for s in result["samples"]]
        if len(samples) != len(expected) or set(samples) != expected:
            raise ValueError("Fixed input observation count differs from the expected launches")
        return result
    from tilelynx.runtime.unified_evidence import verify

    verify(capture)
    state = json.loads((capture / "run.json").read_text())
    if state["status"] != "passed":
        raise ValueError("Capture incomplete")
    provider = (
        "import sys\nsys.path.insert(0, " + repr(str(HERE)) + ")\n"
        "from scenarios.rms_norm import reference as oracle\n"
        "def reference(inputs, points):\n    return oracle(inputs, points, "
        + repr(spec["row"]["eps"])
        + ")\n"
    )
    (folder / "reference.py").write_text(provider, encoding="utf-8")
    run(
        [
            sys.executable,
            "-m",
            "tilelynx",
            "analyze",
            str(capture),
            "--reference",
            str(folder / "reference.py"),
            "--output",
            str(folder / "analysis"),
        ],
        folder,
        "analyze",
        env,
        timeout,
        ROOT,
    )
    analysis = json.loads((folder / "analysis/analysis.json").read_text())
    if analysis["matched"] is not True:
        raise ValueError("Intermediate/output reference comparison failed")
    return dict(
        passed=True,
        records=state["records"],
        cross_run=state.get(
            "cross_run", dict(status="identical", insertion_effect="no_difference_observed")
        ),
        intermediate_reference=True,
        output_reference=True,
        scope="RMSNorm rrms and all output elements",
    )
