"""Whole-repository manifest inventory and isolated, resumable GPU scanning."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading

from inventory import implementation_hashes, attach, git, inventory, save
from manifest_workloads import catalog

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def aggregate(files, results):
    rows = []
    for file in files:
        checks = [
            (r["op"], r["case_id"], f)
            for r in results
            for f in r.get("files", [])
            if f["path"] == file["path"]
        ]
        executed = any(file["path"] in r.get("executed_files", []) for r in results)
        passes = [dict(op=op, case_id=case) for op, case, f in checks if f["status"] == "passed"]
        failures = [
            dict(op=op, case_id=case, error=f.get("error"))
            for op, case, f in checks
            if f["status"] != "passed"
        ]
        status = (
            "mixed"
            if passes and failures
            else "passed"
            if passes
            else "failed"
            if failures
            else "executed_not_checked"
            if executed
            else "not_tested"
        )
        rows.append(dict(file, status=status, passes=passes, failures=failures))
    covered = sum(r["status"] == "passed" for r in rows)
    return dict(
        covered_files=covered,
        total_files=len(rows),
        percent=round(100 * covered / len(rows), 2),
        files=rows,
        cases=len(results),
        outcomes=dict(Counter(r["status"] for r in results)),
        references=dict(
            Counter(
                "passed"
                if r.get("reference", {}).get("passed") is True
                else "failed"
                if r.get("reference", {}).get("passed") is False
                else "unavailable"
                for r in results
            )
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tileops", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--gpus", default="0", help="One worker per listed physical GPU, e.g. 4,6")
    p.add_argument("--workloads", choices=("smoke", "all"), default="smoke")
    p.add_argument(
        "--op", action="append", help="Optional exact op filter; default is every manifest entry"
    )
    p.add_argument(
        "--max-mib", type=int, default=256, help="Sum of declared input/output tensor bytes"
    )
    p.add_argument("--timeout", type=int, default=120, help="Per-process phase timeout in seconds")
    p.add_argument("--seed", type=int, default=20261118)
    p.add_argument("--compiler-evidence", action="store_true")
    p.add_argument(
        "--capture-every-case",
        action="store_true",
        help="Otherwise reuse a passed file-level capture; every selected Op still runs",
    )
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    root = attach(args.tileops)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=args.resume)
    files, entries = inventory(root), catalog()
    if args.op and set(args.op) - {e["op"] for e in entries}:
        p.error("Unknown op filter")
    impl = implementation_hashes()
    identity = dict(
        revision=git(root, "rev-parse", "HEAD"),
        workloads=args.workloads,
        op=args.op,
        max_mib=args.max_mib,
        timeout=args.timeout,
        seed=args.seed,
        compiler_evidence=args.compiler_evidence,
        capture_every_case=args.capture_every_case,
        implementation=impl,
    )
    if args.resume:
        if json.loads((output / "identity.json").read_text()) != identity:
            raise ValueError("Resume requires identical upstream, implementation and scan options")
    else:
        save(output / "identity.json", identity)
    save(output / "catalog.json", entries)
    save(output / "inventory.json", files)
    jobs, results = [], []
    for entry in entries:
        if args.op and entry["op"] not in args.op:
            continue
        candidates = [c for c in entry["cases"] if "error" not in c]
        candidates.sort(key=lambda c: c["tensor_bytes"])
        selected = candidates[:1] if args.workloads == "smoke" else candidates
        if not selected:
            results.append(
                dict(
                    op=entry["op"],
                    case_id=None,
                    status="not_runnable",
                    error=entry.get("error", "No valid implemented workload"),
                )
            )
        for c in selected:
            label = (
                entry["op"]
                + "-"
                + hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()[:12]
            )
            folder = output / "cases" / label
            if args.resume and (folder / "result.json").exists():
                results.append(json.loads((folder / "result.json").read_text()))
                continue
            if c["tensor_bytes"] > args.max_mib * 1024**2:
                results.append(
                    dict(
                        op=entry["op"],
                        case_id=c["case_id"],
                        status="resource_limit",
                        tensor_bytes=c["tensor_bytes"],
                    )
                )
                continue
            jobs.append(
                dict(
                    c,
                    op=entry["op"],
                    output=str(folder),
                    tileops=str(root),
                    revision=identity["revision"],
                    seed=args.seed,
                    max_bytes=args.max_mib * 1024**2,
                    timeout=args.timeout,
                    compiler_evidence=args.compiler_evidence,
                    inventory=files,
                )
            )
    save(output / "jobs.json", jobs)
    gpu_queue = queue.Queue()
    gpus = args.gpus.split(",")
    if len(set(gpus)) != len(gpus):
        p.error("Duplicate GPU IDs")
    for gpu in gpus:
        gpu_queue.put(gpu)
    checked_files = {
        f["path"] for r in results for f in r.get("files", []) if f["status"] == "passed"
    }
    coverage_lock = threading.Lock()

    def persist(complete=False):
        summary = aggregate(files, results)
        summary.update(
            revision=identity["revision"],
            workload_mode=args.workloads,
            capture_mode="every_case" if args.capture_every_case else "file_representatives",
            manifest_ops=len(entries),
            manifest_calls=sum(len(e["cases"]) for e in entries),
            selected_ops=len({r["op"] for r in results} | {j["op"] for j in jobs}),
            planned_jobs=len(jobs),
            complete=complete,
            completed_jobs=sum("elapsed_seconds" in r for r in results),
        )
        save(output / "results.json", results)
        save(output / "summary.json", summary)

    def execute(job):
        gpu = gpu_queue.get()
        try:
            folder = Path(job["output"])
            folder.mkdir(parents=True, exist_ok=True)
            with coverage_lock:
                job["previously_checked_files"] = (
                    [] if args.capture_every_case else sorted(checked_files)
                )
            save(folder / "job.json", job)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, TILELANG_DISABLE_CACHE="1")
            with (folder / "worker.log").open("w") as stream:
                process = subprocess.run(
                    [sys.executable, str(HERE / "worker.py"), str(folder / "job.json")],
                    cwd=ROOT,
                    env=env,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                )
            if (folder / "result.json").exists():
                result = json.loads((folder / "result.json").read_text())
            else:
                result = dict(
                    op=job["op"],
                    case_id=job["case_id"],
                    status="worker_failed",
                    returncode=process.returncode,
                )
            with coverage_lock:
                checked_files.update(
                    f["path"] for f in result.get("files", []) if f["status"] == "passed"
                )
            return result
        finally:
            gpu_queue.put(gpu)

    persist()
    print(
        json.dumps(
            dict(
                manifest_ops=len(entries),
                manifest_calls=sum(len(e["cases"]) for e in entries),
                jobs=len(jobs),
                gpus=gpus,
            )
        ),
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        for future in as_completed([pool.submit(execute, job) for job in jobs]):
            r = future.result()
            results.append(r)
            persist()
            print(
                json.dumps(dict(completed=len(results), op=r["op"], status=r["status"])), flush=True
            )
    persist(complete=True)
    from scan_report import write

    write(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
