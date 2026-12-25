"""Plan every fixed manifest Op, preserving failed and untested rows in the denominator."""

import argparse
import json
import os
from pathlib import Path
import sys
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
import fixed_cases
from criteria import ACCEPTED
from inventory import implementation_hashes, attach, git, inventory, save, sha
from processes import run

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tileops", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--gpu", required=True, type=int)
    p.add_argument("--case", action="append")
    p.add_argument("--timeout", type=int, default=240)
    p.add_argument("--accept", action="store_true")
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    if not 1 <= args.jobs <= 4 or args.gpu < 0 or args.timeout <= 0:
        raise ValueError("Choose a GPU, positive timeout and one to four workers")
    gpu_info = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(args.gpu),
            "--query-gpu=index,uuid,name,compute_mode,memory.used",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    if args.jobs > 1 and "Exclusive" in gpu_info:
        raise ValueError("An exclusive-process GPU requires --jobs 1")
    catalog = json.loads((HERE / "cases/repository.json").read_text())
    suite = HERE / "cases/repository-observations.json"
    root = attach(args.tileops)
    if git(root, "rev-parse", "HEAD") != catalog["tileops_revision"]:
        raise ValueError("Pinned upstream revision changed")
    from tileops.manifest import load_manifest

    manifest = load_manifest()
    if {c["op"] for c in catalog["cases"]} != set(manifest):
        raise ValueError("Fixed catalog must cover the entire manifest")
    cases = catalog["cases"]
    if args.case:
        if set(args.case) - {c["id"] for c in cases}:
            raise ValueError("Unknown case ID")
        cases = [c for c in cases if c["id"] in args.case]
    frozen, reviewed = {}, {}
    if args.accept or any("reviewed_case" in case for case in cases):
        frozen = fixed_cases.frozen_plans(catalog, fixed_cases.load(suite))
        reviewed = fixed_cases.reviewed_plans(catalog, frozen)
    from acceptance import registrations

    for case in cases:
        actual = registrations(root, case["op"], manifest[case["op"]])
        if (
            actual["op_source"] != case["op_source"]
            or sorted({k["source"] for k in actual["implementations"]}) != case["kernel_sources"]
        ):
            raise ValueError("Fixed Op registration paths changed: " + case["op"])
        if any(
            sha(root / filename) != expected for filename, expected in case["source_sha256"].items()
        ):
            raise ValueError("Fixed Op implementation source changed: " + case["op"])
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    save(output / "catalog.json", catalog)
    files = inventory(root)
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=str(args.gpu),
        TILELANG_DISABLE_CACHE="1",
        PYTHONHASHSEED="0",
    )
    save(
        output / "identity.json",
        dict(
            tileops_revision=catalog["tileops_revision"],
            catalog_sha256=sha(HERE / "cases/repository.json"),
            suite_sha256=sha(suite) if args.accept else None,
            mode="frozen" if args.accept else "exploratory",
            seed=catalog["seed"],
            gpu=gpu_info,
            implementation=implementation_hashes(),
        ),
    )

    def execute(selected):
        print("Starting " + selected["op"], flush=True)
        folder = output / "cases" / selected["id"]
        folder.mkdir(parents=True)
        job = dict(
            selection=selected,
            expected_plan=frozen[selected["id"]] if args.accept else reviewed.get(selected["id"]),
            tileops=str(root),
            revision=catalog["tileops_revision"],
            seed=catalog["seed"],
            output=str(folder),
            inventory=files,
            accept=args.accept,
            max_bytes=selected.get("input_budget_bytes", 512 * 1024 * 1024),
            timeout=max(args.timeout, selected.get("timeout_seconds", 0)),
        )
        save(folder / "job.json", job)
        try:
            run(
                [sys.executable, str(HERE / "plan_worker.py"), str(folder / "job.json")],
                folder,
                "worker",
                env,
                job["timeout"] * (12 if args.accept else 1) + 180,
                ROOT,
            )
            name = "result.json" if args.accept else "plan-result.json"
            result = json.loads((folder / name).read_text())
        except Exception as exc:
            result = dict(
                op=selected["op"],
                id=selected["id"],
                fixed_case_id=selected["id"],
                status="worker_failed",
                error=str(exc),
            )
        return result, folder

    results, planned = [], []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(execute, selected) for selected in cases]
        for future in as_completed(futures):
            result, folder = future.result()
            results.append(result)
            if (folder / "fixed-case.json").exists():
                planned.append(json.loads((folder / "fixed-case.json").read_text()))
            print(result["op"] + ": " + result["status"], flush=True)
            save(output / "results.json", results)
            save(
                output / "suite.json",
                dict(
                    schema=2,
                    tileops_revision=catalog["tileops_revision"],
                    seed=catalog["seed"],
                    cases=planned,
                ),
            )
            if args.accept:
                save(
                    output / "summary.json",
                    fixed_cases.summarize(cases, results, len(catalog["cases"])),
                )
    if not args.accept:
        save(
            output / "summary.json",
            dict(
                manifest_ops=len(catalog["cases"]),
                selected_ops=len(cases),
                planned_ops=len(planned),
                failed_ops=len(results) - len(planned),
                acceptance_passed_ops=0,
            ),
        )
    return int(any(r["status"] not in (ACCEPTED if args.accept else {"planned"}) for r in results))


if __name__ == "__main__":
    raise SystemExit(main())
