"""One generic manifest case, isolated from every other case and CUDA context."""

import argparse
import json
import os
from pathlib import Path
import sys
import time

from inventory import attach, git, save, sha
from fixtures import prepare
from discovery import executed_files
from observations import points
from checks import check_capture
from processes import run
from serialization import encode
from criteria import ACCEPTED, classify, reference_status

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("job")
    args = p.parse_args()
    job = json.loads(Path(args.job).read_text())
    fixed = job.get("fixed_case")
    folder = Path(job["output"])
    folder.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    result = dict(
        op=job["op"],
        case_id=job["case_id"],
        status="failed",
        phase="prepare",
        executed_files=[],
        files=[],
        previously_checked_files=[],
        reference=dict(passed=None, status="not_run"),
    )
    if fixed:
        result["fixed_case_id"] = fixed["id"]
    try:
        root = attach(job["tileops"])
        if git(root, "rev-parse", "HEAD") != job["revision"]:
            raise ValueError("Pinned upstream revision changed")
        if fixed:
            import fixed_cases

            configs = {
                path: fixed_cases.monitor(root, fixed, path) for path in fixed_cases.sources(fixed)
            }
        spec = prepare(
            root,
            folder,
            job["op"],
            job["workload"],
            job["dtype_case"],
            job["seed"],
            scenario=("upstream-op" if fixed.get("oracle") == "upstream" else "fixed-op")
            if fixed
            else "generic",
            max_bytes=job["max_bytes"],
            row_index=job.get("row_index"),
            timeout=job["timeout"],
            generation_device=fixed.get("input_device", "cpu") if fixed else "cpu",
        )
        if fixed and (
            encode(spec["row"]) != fixed["workload_row"] or spec["inputs"] != fixed["input_specs"]
        ):
            raise ValueError(
                "Fixed workload parameters or materialized input specifications changed"
            )
        save(folder / "inventory.json", job["inventory"])
        env = dict(os.environ, TILELANG_DISABLE_CACHE="1", PYTHONHASHSEED="0")
        driver = [sys.executable, str(HERE / "driver.py"), "--case", str(folder / "case.json")]
        result["phase"] = "discovery"
        run(driver + ["--discover"], folder, "discover", env, job["timeout"], ROOT)
        execution = json.loads((folder / "discovery/execution.json").read_text())
        result["reference"] = json.loads((folder / "discovery/reference.json").read_text())
        result["environment"] = json.loads((folder / "discovery/environment.json").read_text())
        if fixed:
            fixed_cases.validate_execution(execution, fixed)
            result["actual_launches"] = len(execution["launches"])
        if not execution["launches"]:
            result.update(status="no_tilelang_launch", phase="done")
        else:
            executed = executed_files(execution)
            result["executed_files"] = executed
            active = {launch["compile"] for launch in execution["launches"]}
            result["phase"] = "capture"
            for idx, filename in enumerate(executed):
                if not fixed and filename in job.get("previously_checked_files", []):
                    result["previously_checked_files"].append(filename)
                    continue
                item = dict(path=filename, status="failed")
                result["files"].append(item)
                where = folder / f"file-{idx}"
                where.mkdir()
                try:
                    compiled = [
                        c
                        for c in execution["compiles"]
                        if c["compile"] in active and filename in c["source_candidates"]
                    ]
                    if fixed:
                        cfg = configs[filename]
                        bindings = fixed.get("bindings", {})
                    else:
                        cfg, bindings = points(root / filename, compiled)
                    save(where / "monitor.json", cfg)
                    save(where / "bindings.json", bindings)
                    command = [
                        sys.executable,
                        "-m",
                        "tilelynx",
                        "run",
                        str(HERE / "driver.py"),
                        "--source",
                        str(root / filename),
                        "--monitor",
                        str(where / "monitor.json"),
                        "--timeout",
                        str(job["timeout"]),
                        "--output",
                        str(where / "capture"),
                    ]
                    if job.get("compiler_evidence"):
                        command += ["--layout", "--ir-provenance"]
                    command += ["--", "--case", str(folder / "case.json")]
                    # Exit 2 can report a reference mismatch with valid capture
                    # evidence. The independent checks below still must pass.
                    run(
                        command,
                        where,
                        "capture",
                        env,
                        job["timeout"] * 2 + 30,
                        ROOT,
                        accepted=(0, 2),
                    )
                    if fixed:
                        import fixed_checks

                        check = fixed_checks.check(
                            where, fixed, spec, env, job["timeout"], source=filename
                        )
                        item["checks"] = check
                        item["references"] = {}
                        for phase in ("baseline", "instrumented"):
                            oracle = json.loads(
                                (where / "capture" / phase / "reference.json").read_text()
                            )
                            item["references"][phase] = oracle
                            if reference_status(oracle) == "failed":
                                raise ValueError(f"{phase} output oracle did not pass")
                    else:
                        check = check_capture(where / "capture", bindings)
                    captured = json.loads(
                        (where / "capture/instrumented/execution.json").read_text()
                    )
                    if len(captured["launches"]) != len(execution["launches"]):
                        raise ValueError("Discovery/capture launch cardinality differs")
                    report = [
                        sys.executable,
                        "-m",
                        "tilelynx",
                        "report",
                        str(where / "capture"),
                        "--output",
                        str(where / "report"),
                    ]
                    if (where / "analysis").exists():
                        report += ["--analysis", str(where / "analysis")]
                    run(report, where, "report", env, job["timeout"], ROOT)
                    item.update(
                        status="passed",
                        checks=check,
                        compiler_evidence=job.get("compiler_evidence", False),
                    )
                    if fixed:
                        item["status"], item["acceptance"] = classify(check, item["references"])
                    elif check.get("cross_run", {}).get("insertion_effect") == "unresolved":
                        item["status"] = "comparison_review_required"
                except Exception as exc:
                    item.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                    errors = sorted((where / "capture").glob("*/stderr.log"))
                    if errors:
                        item["worker_error"] = "\n".join(
                            errors[-1].read_text(errors="replace").splitlines()[-16:]
                        )
            if (
                git(root, "status", "--porcelain")
                or sha(folder / "inputs.pt") != spec["input_sha256"]
            ):
                raise ValueError("Checkout or inputs changed during testing")
            statuses = {f["status"] for f in result["files"]}
            result.update(
                status="passed" if statuses <= {"passed"} else "capture_failed", phase="done"
            )
            if statuses <= ACCEPTED and "passed_with_variation" in statuses:
                result["status"] = "passed_with_variation"
            if statuses <= ACCEPTED | {"reference_partial"} and "reference_partial" in statuses:
                result["status"] = "reference_partial"
            if (
                statuses <= ACCEPTED | {"comparison_review_required"}
                and "comparison_review_required" in statuses
            ):
                result["status"] = "comparison_review_required"
            if not result["files"]:
                result["status"] = "baseline_only_file_previously_checked"
            if fixed and reference_status(result["reference"]) == "failed":
                result["status"] = "reference_failed"
            elif (
                fixed
                and reference_status(result["reference"]) == "partial"
                and result["status"] in ACCEPTED
            ):
                result["status"] = "reference_partial"
            elif not fixed and result["reference"].get("passed") is False:
                result["status"] = "reference_failed"
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        if isinstance(exc, TimeoutError):
            result["status"] = "timeout"
        elif "resource_limit:" in str(exc):
            result["status"] = "resource_limit"
        elif "OpNotAvailableError" in str(exc):
            result["status"] = "backend_unavailable"
        elif result["phase"] == "discovery":
            result["status"] = "baseline_failed"
    result["elapsed_seconds"] = round(time.monotonic() - started, 2)
    save(folder / "result.json", result)
    print(json.dumps({k: v for k, v in result.items() if k not in ("files", "error")}), flush=True)
    return 0 if result["status"] in ACCEPTED else 2


if __name__ == "__main__":
    raise SystemExit(main())
