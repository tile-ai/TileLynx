"""Check external TileOPs evidence against one build and stage its release files."""

import argparse
from datetime import date
from email.parser import BytesParser
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import zipfile

from fixed_cases import (
    check_plan,
    expected_samples,
    frozen_plans,
    load,
    plan_digest,
    sources,
    summarize,
)
from inventory import git, save, sha

CASES = Path(__file__).resolve().parent / "cases"


def verified_inputs(dist, source_root=None):
    """Compare the complete build manifest and source ZIP with the checked-out revision."""
    root = CASES.parents[2]
    if git(root, "status", "--porcelain"):
        raise ValueError("Use a clean validation checkout")
    if source_root is None:
        source_root = next((p for p in dist.resolve().parents if (p / ".git").exists()), None)
    if source_root is None:
        raise ValueError("Supply --source-root for distributions outside the source checkout")
    revision = git(source_root, "rev-parse", "HEAD")
    build = read(dist.parent / "summary.json")
    if build.get("source_commit") != revision or build.get("status") != "passed":
        raise ValueError("Source checkout does not match the validated build")
    (wheel,) = dist.glob("*.whl")
    (source,) = dist.glob("*.tar.gz")
    (bundle,) = dist.glob("*-source.zip")
    files = wheel, source, bundle
    hashes = {p.name: sha(p) for p in files}
    checksums = (dist / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    if (
        build["release_sha256"] != hashes
        or build["wheel_sha256"] != hashes[wheel.name]
        or build["sdist_sha256"] != hashes[source.name]
        or sorted(checksums) != sorted(f"{digest}  {name}" for name, digest in hashes.items())
    ):
        raise ValueError("Distribution checksums do not match the validated build")
    data = subprocess.check_output(["git", "archive", "--format=zip", revision], cwd=source_root)
    prefix = bundle.name.removesuffix("-source.zip") + "/"
    with zipfile.ZipFile(io.BytesIO(data)) as tracked, zipfile.ZipFile(bundle) as shipped:
        paths = [p for p in tracked.namelist() if not p.endswith("/")]
        if sorted(shipped.namelist()) != sorted(prefix + p for p in paths) or any(
            shipped.read(prefix + p) != tracked.read(p) for p in paths
        ):
            raise ValueError("Source ZIP differs from the Git commit")
    return files, dict(source_commit=revision, validation_commit=git(root, "rev-parse", "HEAD"))


def verify_batches(record, case_ids):
    """Each fixed case belongs to exactly one nonempty batch and one result row."""
    batches = record.get("batches")
    if not isinstance(batches, list) or not batches:
        raise ValueError("Missing release batches")
    owners, names = {}, set()
    for batch in batches:
        if not isinstance(batch, dict):
            raise ValueError("Invalid batch entry")
        name, ids = batch.get("batch"), batch.get("cases")
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("Missing or duplicate batch name")
        names.add(name)
        if not isinstance(ids, list) or not ids or not batch.get("gpu"):
            raise ValueError(f"Empty batch or missing GPU: {name}")
        for field in ("results_sha256", "log_sha256"):
            digest = batch.get(field)
            if (
                not isinstance(digest, str)
                or not re.fullmatch("[0-9a-f]{64}", digest)
                or digest == "0" * 64
            ):
                raise ValueError(f"Missing or invalid {field} for {name}")
        for key in ids:
            if not isinstance(key, str) or key not in case_ids or key in owners:
                raise ValueError(f"Unknown or repeated case in {name}: {key}")
            owners[key] = name
    if owners.keys() != set(case_ids):
        raise ValueError("Incomplete batch coverage")
    for row in record["results"]:
        if row["case_id"] not in owners or row.get("batch") != owners[row["case_id"]]:
            raise ValueError(f"Wrong batch for {row['case_id']}")


def verify_results(record, catalog, suite, revisions):
    cases = catalog["cases"]
    plans = frozen_plans(catalog, suite)
    if record.get("schema") != 3:
        raise ValueError("Release evidence must include observed plan hashes (schema 3)")
    for key in ("source_commit", "validation_commit"):
        if record.get(key) != revisions[key]:
            raise ValueError(f"Evidence does not match checked-out {key}")
    verify_batches(record, plans)
    if record["actual_plans_sha256"] != plan_digest(plans):
        raise ValueError("Actual observation plans differ from the frozen suite")
    rows = record["results"]
    summary = summarize(cases, [dict(r, fixed_case_id=r["case_id"]) for r in rows], len(cases))
    if summary != record["summary"] or summary["passed_ops"] != len(cases):
        raise ValueError("Full, consistent fixed Op results required")
    for key in ("seed", "tileops_revision"):
        if record[key] != catalog[key] or record[key] != suite[key]:
            raise ValueError(f"Unexpected {key}")

    reports = samples = 0
    for row in rows:
        plan = plans[row["case_id"]]
        if row.get("actual_plan_sha256") != plan_digest(plan):
            raise ValueError(f"Observation plan mismatch for {row['case_id']}")
        if (
            any(row[k] != plan[k] for k in ("op", "workload", "row_index"))
            or row["actual_launches"] != plan["expected_launches"]
            or row["discovery_reference"]["passed"] is not True
            or sorted(f["path"] for f in row["files"]) != sources(plan)
        ):
            raise ValueError(f"Unexpected workload or source plan for {row['op']}")
        status = "passed"
        for file in row["files"]:
            reports += 1
            count = len(expected_samples(plan, file["path"]))
            samples += count
            decision = file["acceptance"]
            variation = file["cross_run"]["status"]
            if variation == "different":
                status = "passed_with_variation"
            if (
                variation not in ("identical", "different")
                or file["status"]
                != ("passed" if variation == "identical" else "passed_with_variation")
                or decision["cross_run"] != variation
                or decision["capture_fidelity"] != "passed"
                or file["records"] != count
                or any(
                    file["references"][mode]["passed"] is not True
                    or decision["reference_coverage"][mode] != "complete"
                    for mode in ("baseline", "instrumented")
                )
            ):
                raise ValueError(f"Invalid observation or reference for {row['op']}")
        if row["status"] != status:
            raise ValueError(f"Inconsistent variation for {row['op']}")
    if (reports, samples) != (record["reports"], record["records"]):
        raise ValueError("Incorrect report or sample count")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def collect(dist, batches, output, source_root=None):
    """Bind disjoint Docker runs to the installed wheel, validated build and test checkout."""
    root = CASES.parents[2]
    (wheel, source, _), revisions = verified_inputs(dist, source_root)
    catalog = read(CASES / "repository.json")
    suite = load(CASES / "repository-observations.json")
    frozen = frozen_plans(catalog, suite)
    with zipfile.ZipFile(wheel) as archive:
        (metadata,) = [p for p in archive.namelist() if p.endswith(".dist-info/METADATA")]
        version = BytesParser().parsebytes(archive.read(metadata))["Version"]
        files = {
            p: hashlib.sha256(archive.read(p)).hexdigest()
            for p in archive.namelist()
            if p.startswith("tilelynx/")
        }
    files.update({p.relative_to(root).as_posix(): sha(p) for p in CASES.parent.rglob("*.py")})
    hashes = dict(
        catalog_sha256=sha(CASES / "repository.json"),
        suite_sha256=sha(CASES / "repository-observations.json"),
    )
    actual, rows, runs = {}, [], []
    for batch in batches:
        folder = batch / "tileops"
        identity = read(folder / "identity.json")
        log = (batch / "run.log").read_text(encoding="utf-8")
        if f"{sha(wheel)}  /wheel/{wheel.name}" not in log.splitlines():
            raise ValueError(f"Wheel not found in {batch} log")
        for key, value in dict(hashes, mode="frozen", implementation=files).items():
            check_plan(identity[key], value, f"{batch}.{key}")
        plans = read(folder / "suite.json")
        for key in ("seed", "tileops_revision"):
            check_plan(plans[key], suite[key], key)
            check_plan(identity[key], suite[key], key)
        results = read(folder / "results.json")
        selected = {r["fixed_case_id"] for r in results}
        if len(selected) != len(results) or selected & actual.keys():
            raise ValueError(f"Duplicate case in {batch}")
        if len(plans["cases"]) != len(selected) or {p["id"] for p in plans["cases"]} != selected:
            raise ValueError(f"Plans and results differ in {batch}")
        for p in plans["cases"]:
            check_plan(p, frozen[p["id"]], p["id"])
            actual[p["id"]] = p
        for r in results:
            key = r["fixed_case_id"]
            case = actual[key]
            path = folder / "cases" / key / "result.json"
            check_plan(read(path), r, key)
            if r["actual_plan_sha256"] != plan_digest(case):
                raise ValueError(f"Invalid plan hash for {key}")
            items = []
            for f in r["files"]:
                checks = f["checks"]
                items.append(
                    dict(
                        path=f["path"],
                        status=f["status"],
                        records=checks["records"],
                        acceptance=f["acceptance"],
                        cross_run=checks["cross_run"],
                        references=f["references"],
                    )
                )
            rows.append(
                dict(
                    case_id=key,
                    batch=batch.name,
                    op=r["op"],
                    status=r["status"],
                    files=items,
                    workload=case["workload"],
                    row_index=case["row_index"],
                    actual_launches=r["actual_launches"],
                    discovery_reference=r["reference"],
                    actual_plan_sha256=r["actual_plan_sha256"],
                    result_sha256=sha(path),
                )
            )
        runs.append(
            dict(
                batch=batch.name,
                gpu=identity["gpu"],
                cases=sorted(selected),
                results_sha256=sha(folder / "results.json"),
                log_sha256=sha(batch / "run.log"),
            )
        )
    rows.sort(key=lambda r: r["case_id"])
    summary = summarize(
        catalog["cases"], [dict(r, fixed_case_id=r["case_id"]) for r in rows], len(catalog["cases"])
    )
    record = dict(
        schema=3,
        date=date.today().isoformat(),
        version=version,
        **revisions,
        wheel_sha256=sha(wheel),
        test_input_sdist_sha256=sha(source),
        **hashes,
        seed=suite["seed"],
        tileops_revision=suite["tileops_revision"],
        actual_plans_sha256=plan_digest(actual),
        batches=runs,
        results=rows,
        summary=summary,
        reports=sum(len(r["files"]) for r in rows),
        records=sum(f["records"] for r in rows for f in r["files"]),
    )
    verify_results(record, catalog, suite, revisions)
    output.mkdir(parents=True, exist_ok=False)
    save(output / "record.json", record)


def stage(dist, evidence, output, source_root=None):
    files, revisions = verified_inputs(dist, source_root)
    wheel, source, _ = files
    with zipfile.ZipFile(wheel) as archive:
        (metadata,) = [name for name in archive.namelist() if name.endswith(".dist-info/METADATA")]
        version = BytesParser().parsebytes(archive.read(metadata))["Version"]
    record = json.loads(evidence.read_text(encoding="utf-8"))
    if (
        record["schema"] != 3
        or record["version"] != version
        or record["wheel_sha256"] != sha(wheel)
    ):
        raise ValueError("Evidence does not describe this wheel")
    if record["test_input_sdist_sha256"] != sha(source):
        raise ValueError("Evidence does not describe this input sdist")
    catalog = CASES / "repository.json"
    suite = CASES / "repository-observations.json"
    with tarfile.open(source) as archive:
        for path, key in ((catalog, "catalog_sha256"), (suite, "suite_sha256")):
            member = f"tilelynx-{version}/tests/tileops/cases/{path.name}"
            if record[key] != sha(path) or (
                member in archive.getnames()
                and archive.extractfile(member).read() != path.read_bytes()
            ):
                raise ValueError(f"Evidence or source archive mismatch for {path.name}")
    verify_results(record, read(catalog), load(suite), revisions)
    lines = [
        f"# TileLynx {version} fixed Op results",
        "",
        "| Op | Workload | Row | Launches | Status |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for row in sorted(record["results"], key=lambda r: r["op"]):
        lines.append(
            f"| {row['op']} | {row['workload']} | {row['row_index']} | "
            f"{row['actual_launches']} | {row['status']} |"
        )
    output.mkdir(parents=True, exist_ok=False)
    for path in files:
        shutil.copyfile(path, output / path.name)
    shutil.copyfile(evidence, output / "tileops-results.json")
    (output / "tileops-results.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8", newline="\n"
    )
    hashes = "".join(
        f"{sha(p)}  {p.name}\n" for p in sorted(output.iterdir(), key=lambda p: p.name)
    )
    (output / "SHA256SUMS").write_text(hashes, encoding="utf-8", newline="\n")
    print(
        f"Verified {len(record['results'])} fixed workloads for {version}. Files staged in {output}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=Path, required=True)
    parser.add_argument(
        "--source-root", type=Path, help="Source checkout when dist is stored elsewhere"
    )
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--record", type=Path)
    inputs.add_argument(
        "--batch",
        type=Path,
        action="append",
        help="Docker output directory, repeat for disjoint batches",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.batch:
        collect(args.dist, args.batch, args.output, args.source_root)
    else:
        stage(args.dist, args.record, args.output, args.source_root)
