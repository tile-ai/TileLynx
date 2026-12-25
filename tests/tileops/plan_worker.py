"""Discover one frozen workload in an isolated CUDA process and freeze its points."""

import json
import os
from pathlib import Path
import sys
from inventory import attach, git, save
from fixtures import prepare
from processes import run
from planning import build
from fixed_cases import check_plan, plan_digest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    job = json.loads(Path(sys.argv[1]).read_text())
    folder = Path(job["output"])
    selected = job["selection"]
    result = dict(op=selected["op"], id=selected["id"], status="planning_failed")
    try:
        root = attach(job["tileops"])
        if git(root, "rev-parse", "HEAD") != job["revision"]:
            raise ValueError("Upstream revision changed")
        if selected.get("reviewed_case"):
            fixed = job["expected_plan"]
            if fixed["id"] != selected["reviewed_case"]:
                raise ValueError("Reviewed plan does not match the selected workload")
        else:
            spec = prepare(
                root,
                folder,
                selected["op"],
                selected["workload"],
                selected["dtype_case"],
                job["seed"],
                scenario="upstream-op",
                max_bytes=job["max_bytes"],
                row_index=selected["row_index"],
                generation_device=selected.get("input_device", "cpu"),
                timeout=job["timeout"],
            )
            save(folder / "inventory.json", job["inventory"])
            run(
                [
                    sys.executable,
                    str(HERE / "driver.py"),
                    "--case",
                    str(folder / "case.json"),
                    "--discover",
                ],
                folder,
                "discover",
                dict(os.environ),
                job["timeout"],
                ROOT,
            )
            execution = json.loads((folder / "discovery/execution.json").read_text())
            result["reference"] = json.loads((folder / "discovery/reference.json").read_text())
            fixed = build(root, selected, spec, execution)
        save(folder / "fixed-case.json", fixed)
        if job.get("accept"):
            fixed = json.loads((folder / "fixed-case.json").read_text(encoding="utf-8"))
            result["actual_plan_sha256"] = plan_digest(fixed)
            check_plan(fixed, job["expected_plan"], selected["id"])
        result["status"] = "planned"
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    save(folder / "plan-result.json", result)
    print(json.dumps(result), flush=True)
    if job.get("accept"):
        if result["status"] != "planned":
            save(folder / "result.json", dict(result, fixed_case_id=selected["id"]))
            return
        acceptance = folder / "acceptance"
        acceptance.mkdir()
        run_job = dict(
            op=fixed["op"],
            workload=fixed["workload"],
            dtype_case=fixed["dtype_case"],
            row_index=fixed["row_index"],
            case_id=fixed["id"],
            fixed_case=fixed,
            seed=job["seed"],
            tileops=str(root),
            revision=job["revision"],
            output=str(acceptance),
            inventory=job["inventory"],
            max_bytes=job["max_bytes"],
            timeout=job["timeout"],
            compiler_evidence=False,
        )
        save(acceptance / "job.json", run_job)
        run(
            [sys.executable, str(HERE / "worker.py"), str(acceptance / "job.json")],
            folder,
            "accept",
            dict(os.environ),
            job["timeout"] * 10 + 120,
            ROOT,
            accepted=(0, 2),
        )
        accepted = json.loads((acceptance / "result.json").read_text())
        accepted["actual_plan_sha256"] = result["actual_plan_sha256"]
        save(folder / "result.json", accepted)


if __name__ == "__main__":
    main()
