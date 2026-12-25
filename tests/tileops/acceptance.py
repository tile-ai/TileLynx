"""Run selected fixed Op cases independently and summarize by Op (Linux/CUDA)."""

import argparse
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import fixed_cases
from inventory import implementation_hashes, attach, git, inventory, save, sha
from processes import run

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def registrations(root, name, entry):
    from tileops.manifest import op_class

    cls = op_class(name, entry)

    def location(value):
        return str(Path(inspect.getsourcefile(value)).resolve().relative_to(root))

    return dict(
        op_source=location(cls),
        implementations=[
            dict(key=key, class_name=value.__name__, source=location(value))
            for key, value in cls.kernel_types.items()
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tileops", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--gpu", required=True, type=int)
    parser.add_argument(
        "--suite", type=Path, help="Override the reviewed subset with a fixed suite"
    )
    parser.add_argument("--case", action="append", help="Fixed case ID; repeat to select several")
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument(
        "--jobs", type=int, default=1, help="Independent case processes on this GPU"
    )
    args = parser.parse_args()
    if args.gpu < 0 or args.timeout <= 0 or not 1 <= args.jobs <= 4:
        parser.error("Choose a GPU, positive timeout and one to four workers")
    gpu = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(args.gpu),
            "--query-gpu=index,uuid,name,compute_mode,memory.used",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    if args.jobs > 1 and "Exclusive" in gpu:
        parser.error("An exclusive-process GPU requires --jobs 1")
    suite = fixed_cases.load(args.suite) if args.suite else fixed_cases.default_suite()
    cases = suite["cases"]
    if args.case:
        if len(set(args.case)) != len(args.case) or set(args.case) - {c["id"] for c in cases}:
            parser.error("Unknown or duplicate fixed case ID")
        cases = [c for c in cases if c["id"] in args.case]
    root = attach(args.tileops)
    if git(root, "rev-parse", "HEAD") != suite["tileops_revision"]:
        raise ValueError("The suite requires its pinned TileOPs revision")
    from tileops.manifest import load_manifest

    manifest = load_manifest()
    mapping = {c["op"]: registrations(root, c["op"], manifest[c["op"]]) for c in cases}
    files = inventory(root)
    # Validate all frozen anchors before spending GPU time.
    for case in cases:
        for filename in fixed_cases.sources(case):
            fixed_cases.monitor(root, case, filename)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    save(output / "suite.json", suite)
    save(output / "registrations.json", mapping)
    save(output / "inventory.json", files)
    save(
        output / "identity.json",
        dict(
            tileops_revision=suite["tileops_revision"],
            suite_sha256=sha(args.suite or output / "suite.json"),
            selected_cases=[c["id"] for c in cases],
            seed=suite["seed"],
            gpu=gpu,
            implementation=implementation_hashes(),
        ),
    )
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=str(args.gpu),
        TILELANG_DISABLE_CACHE="1",
        PYTHONHASHSEED="0",
    )

    def execute(case):
        folder = output / "cases" / case["id"]
        folder.mkdir(parents=True)
        job = dict(
            op=case["op"],
            workload=case["workload"],
            dtype_case=case["dtype_case"],
            row_index=case["row_index"],
            case_id=case["id"],
            fixed_case=case,
            seed=suite["seed"],
            tileops=str(root),
            revision=suite["tileops_revision"],
            output=str(folder),
            inventory=files,
            max_bytes=case.get("input_budget_bytes", 256 * 1024 * 1024),
            timeout=max(args.timeout, case.get("timeout_seconds", 0)),
            compiler_evidence=False,
        )
        save(folder / "job.json", job)
        print(f"Running {case['op']} / {case['id']}", flush=True)
        try:
            run(
                [sys.executable, str(HERE / "worker.py"), str(folder / "job.json")],
                folder,
                "worker",
                env,
                job["timeout"] * 10 + 120,
                ROOT,
                accepted=(0, 2),
            )
            result = json.loads((folder / "result.json").read_text())
        except Exception as exc:
            result = dict(
                op=case["op"], fixed_case_id=case["id"], status="worker_failed", error=str(exc)
            )
            save(folder / "result.json", result)
        print(f"  {result['status']}", flush=True)
        return result

    results = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for future in as_completed([pool.submit(execute, case) for case in cases]):
            results.append(future.result())
            save(output / "results.json", results)
            save(output / "summary.json", fixed_cases.summarize(cases, results, len(manifest)))
    summary = fixed_cases.summarize(cases, results, len(manifest))
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if summary["passed_ops"] == summary["selected_ops"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
