"""Inspect snapshot costs in a saved fixed-Op campaign without loading tensor data."""

import argparse
from collections import Counter
import json
from pathlib import Path

METRICS = (
    "snapshots",
    "snapshot_bytes",
    "single_contiguous_bytes",
    "shared_group_bytes",
    "single_strided_bytes",
    "report_snapshot_bytes",
    "capture_file_bytes",
    "report_file_bytes",
    "unique_bytes_per_capture",
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def contiguous(item):
    if len(item["shape"]) != len(item["stride"]):
        raise ValueError("inconsistent shape and stride ranks")
    step = 1
    for n, stride in reversed(list(zip(item["shape"], item["stride"]))):
        if n > 1 and stride != step:
            return False
        step *= n
    return True


def profile_case(row, folder):
    counts = Counter(dict.fromkeys(METRICS, 0))
    durations, unique = Counter(), {}
    if not row["files"]:
        raise ValueError("no captured files")
    if read(folder / "case.json")["op"] != row["op"]:
        raise ValueError("artifact belongs to a different Op")
    # Reject out-of-order markers and intervals inconsistent with the worker's clock.
    previous = (folder / "job.json").stat().st_mtime_ns
    valid = True

    def mark(name, file):
        nonlocal previous, valid
        stamp = file.stat().st_mtime_ns
        valid &= stamp >= previous
        durations[name] += (stamp - previous) / 1e9
        previous = stamp

    mark("prepare", folder / "discover-command.json")
    for idx in range(len(row["files"])):
        root = folder / f"file-{idx}"
        capture, copied = root / "capture", root / "report/evidence/capture"
        seen, contents = set(), {}
        mark("discovery" if not idx else "between_files", root / "capture-command.json")
        for mode in ("baseline", "instrumented"):
            worker = capture / mode
            execution = read(worker / "execution.json")
            for call in execution["launches"]:
                launch = worker / "launches" / str(call["launch"])
                for phase in ("before", "after"):
                    items = [it for it in read(launch / f"{phase}.json") if it["kind"] == "tensor"]
                    groups = Counter(it["alias_group"] for it in items)
                    for item in items:
                        path = launch / item["file"]
                        size = item["bytes"]
                        for key, location in (
                            ("capture_file_bytes", path),
                            ("report_file_bytes", copied / path.relative_to(capture)),
                        ):
                            info = location.stat()
                            if info.st_size != size:
                                raise ValueError("snapshot or report copy has an unexpected length")
                            identity = (key, info.st_dev, info.st_ino)
                            if not info.st_ino or identity not in seen:
                                counts[key] += size
                                seen.add(identity)
                        counts["snapshots"] += 1
                        counts["snapshot_bytes"] += size
                        counts["report_snapshot_bytes"] += size
                        if groups[item["alias_group"]] > 1:
                            counts["shared_group_bytes"] += size
                        elif contiguous(item):
                            counts["single_contiguous_bytes"] += size
                        else:
                            counts["single_strided_bytes"] += size
                        contents[item["sha256"], size] = size
            mark(mode, worker / "process.json")
        counts["unique_bytes_per_capture"] += sum(contents.values())
        unique.update(contents)
        mark("post_capture_checks", root / "report-command.json")
        mark("report", root / "report/manifest.json")
    mark("finalize", folder / "result.json")
    elapsed = row["elapsed_seconds"]
    valid &= abs(sum(durations.values()) - elapsed) <= max(1.0, elapsed * 0.02)
    return dict(
        op=row["op"],
        case_id=row["case_id"],
        elapsed_seconds=elapsed,
        files=len(row["files"]),
        unique_snapshot_bytes=sum(unique.values()),
        **counts,
        estimated_seconds=dict(durations) if valid else None,
    )


def profile(path):
    record = read(path)
    # Local results.json is a list. Published combined records instead point
    # to the original worker folders, potentially across multiple machines.
    local = isinstance(record, list)
    rows = record if local else record["results"]
    cases, errors = [], []
    for row in rows:
        try:
            if local:
                folder = path.parent / "cases" / row["case_id"]
                if (folder / "acceptance").is_dir():
                    folder = folder / "acceptance"
            else:
                folder = Path(row["artifact"])
            cases.append(profile_case(row, folder))
        except (OSError, ValueError, KeyError) as exc:
            errors.append(dict(op=row["op"], error=str(exc)))
    timed = [case for case in cases if case["estimated_seconds"] is not None]
    totals = {
        key: sum(c[key] for c in cases) for key in ("files", "unique_snapshot_bytes", *METRICS)
    }
    durations = Counter()
    for case in timed:
        durations.update(case["estimated_seconds"])
    return dict(
        schema=1,
        source_date=None if local else record.get("date"),
        cases=len(cases),
        errors=errors,
        timed_cases=len(timed),
        estimated_seconds=dict(durations),
        totals=totals,
        scope="Logical snapshot bytes from metadata and file sizes. Unique by digest and size within "
        "each Op. Timings are estimated from file timestamps, summed across workers.",
        results=cases,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--record",
        required=True,
        type=Path,
        help="Fixed-Op results.json or combined regression JSON",
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = profile(args.record)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
        file.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("results", "errors")}))
    return int(bool(result["errors"]) or not result["cases"])


if __name__ == "__main__":
    raise SystemExit(main())
