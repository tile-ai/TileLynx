"""Versioned Op acceptance cases; discovery validates, never chooses observations."""

import ast
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

from inventory import sha
from criteria import ACCEPTED


def plan_digest(plan):
    data = json.dumps(plan, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def check_plan(actual, frozen, path=""):
    """Compare JSON values strictly. Object key order is irrelevant, array order is not."""
    if type(actual) is type(frozen):
        if isinstance(frozen, dict):
            for key in sorted(actual.keys() | frozen.keys()):
                if key not in actual or key not in frozen:
                    raise ValueError(f"Plan drift at {path}.{key}: missing or unexpected field")
                check_plan(actual[key], frozen[key], f"{path}.{key}")
            return
        if isinstance(frozen, list) and len(actual) == len(frozen):
            for i, (a, b) in enumerate(zip(actual, frozen)):
                check_plan(a, b, f"{path}[{i}]")
            return
        if plan_digest(actual) == plan_digest(frozen):
            return
    raise ValueError(f"Plan drift at {path}: expected {str(frozen)[:120]}, got {str(actual)[:120]}")


def frozen_plans(catalog, suite):
    for key in ("tileops_revision", "seed"):
        check_plan(suite[key], catalog[key], key)
    plans = {c["id"]: c for c in suite["cases"]}
    expected = {c["id"]: c["op"] for c in catalog["cases"]}
    if len(plans) != len(suite["cases"]) or len(expected) != len(catalog["cases"]):
        raise ValueError("Duplicate case ID")
    check_plan({key: c["op"] for key, c in plans.items()}, expected, "cases")
    return plans


def reviewed_plans(catalog, plans):
    """Select the reviewed subset in catalog order without duplicating definitions."""
    selected = {}
    for row in catalog["cases"]:
        if "reviewed_case" not in row:
            continue
        key = row["reviewed_case"]
        if key != row["id"] or key not in plans or key in selected:
            raise ValueError(f"Invalid reviewed_case for {row['id']}: {key}")
        for field in ("op", "workload", "row_index", "dtype_case"):
            check_plan(plans[key][field], row[field], f"{key}.{field}")
        selected[key] = plans[key]
    return selected


def default_suite():
    base = Path(__file__).parent / "cases"
    catalog = json.loads((base / "repository.json").read_text(encoding="utf-8"))
    suite = load(base / "repository-observations.json")
    cases = reviewed_plans(catalog, frozen_plans(catalog, suite))
    if not cases:
        raise ValueError("Catalog contains no reviewed cases")
    return dict(suite, cases=list(cases.values()))


def load(path):
    suite = json.loads(Path(path).read_text(encoding="utf-8"))
    if suite["schema"] != 2 or not suite["cases"]:
        raise ValueError("Expected a nonempty schema-2 Op suite")
    ids = [case["id"] for case in suite["cases"]]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate fixed case ID")
    for case in suite["cases"]:
        if case["check"] not in ("input_bits", "snapshot_bits", "rms_intermediate"):
            raise ValueError("Unknown fixed observation check")
        programs = case["programs"]
        points = [p for program in programs for p in program["points"]]
        if not programs or not points or case["expected_launches"] < 1:
            raise ValueError("An acceptance case must observe an actual launch")
        launches = [i for program in programs for i in program["launches"]]
        if sorted(launches) != list(range(case["expected_launches"])):
            raise ValueError("Every expected launch must belong to exactly one program")
        if any(not program["points"] or not program["launches"] for program in programs):
            raise ValueError("Every fixed program needs observations and launches")
        point_ids = [p["id"] for p in points]
        if len(set(point_ids)) != len(point_ids):
            raise ValueError("Duplicate observation ID")
        if case["check"] in ("input_bits", "snapshot_bits") and set(case["bindings"]) != set(
            point_ids
        ):
            raise ValueError("Every input observation needs its own oracle binding")
    return suite


def program_source(case, program):
    return program.get("source", case.get("source"))


def sources(case):
    return sorted({program_source(case, p) for p in case["programs"]})


def monitor(root, case, filename=None):
    if filename is None:
        if len(sources(case)) != 1:
            raise ValueError("Select the source file for a multi-source case")
        filename = sources(case)[0]
    programs = [p for p in case["programs"] if program_source(case, p) == filename]
    if not programs:
        raise ValueError("Source is absent from the fixed case")
    source = (root / filename).resolve()
    hashes = {p.get("source_sha256", case.get("source_sha256")) for p in programs}
    if not source.is_relative_to(root.resolve()) or hashes != {sha(source)}:
        raise ValueError("Fixed observation source identity changed; review the case")
    text = source.read_text(encoding="utf-8")
    functions = [n for n in ast.walk(ast.parse(text)) if isinstance(n, ast.FunctionDef)]
    from tilelynx.source_analysis.functions import Functions

    graph = Functions(ast.parse(text))
    lines = text.splitlines()
    points = []
    for program in programs:
        matched = [
            n
            for n in functions
            if n.lineno == program.get("observation_function_line", program["function_line"])
            and n.name == program.get("observation_function", program["function"])
        ]
        if len(matched) != 1:
            raise ValueError("Fixed prim_func definition is absent")
        function = matched[0]
        decorators = [d.func if isinstance(d, ast.Call) else d for d in function.decorator_list]
        if not any(
            isinstance(d, ast.Attribute) and d.attr in ("prim_func", "macro") for d in decorators
        ):
            raise ValueError("Fixed definition is not a prim_func or macro")
        for point in program["points"]:
            owner = program.get("point_functions", {}).get(point["id"])
            point_function = function
            if owner:
                owners = [
                    n for n in functions if n.name == owner["name"] and n.lineno == owner["line"]
                ]
                if len(owners) != 1:
                    raise ValueError("Explicit observation owner is absent")
                point_function = owners[0]
                entry_function = next(n for n in graph.functions if n.lineno == function.lineno)
                reachable = {(n.name, n.lineno) for n in graph.reachable(entry_function)}
                if (point_function.name, point_function.lineno) not in reachable:
                    raise ValueError(
                        "Explicit observation owner is unreachable from the kernel entry"
                    )
                ds = [
                    d.func if isinstance(d, ast.Call) else d for d in point_function.decorator_list
                ]
                if not any(
                    isinstance(d, ast.Attribute) and d.attr in ("prim_func", "macro") for d in ds
                ):
                    raise ValueError("Explicit observation owner is not a DSL function")
            line = point["line"]
            if not point_function.lineno < line <= point_function.end_lineno:
                raise ValueError("Observation is outside the fixed prim_func")
            if lines[line - 1].strip() != program["anchors"][str(line)]:
                raise ValueError("Fixed source anchor changed")
        points.extend(copy.deepcopy(program["points"]))
    return dict(schema=3, source=str(source), points=points)


def validate_execution(execution, case):
    if len(execution["launches"]) != case["expected_launches"]:
        raise ValueError("Fixed case launch count changed")
    compiled = {c["compile"]: c for c in execution["compiles"]}
    programs = {i: program for program in case["programs"] for i in program["launches"]}
    for ordinal, launch in enumerate(execution["launches"]):
        actual = compiled[launch["compile"]]
        program = programs[ordinal]
        if actual["source_candidates"] != [program_source(case, program)] or actual[
            "function"
        ] != program.get("compiled_function", program["function"]):
            raise ValueError("Fixed case launched a different program")
        # The JIT factory can delegate to a different prim_func in the same file.
        # Its build location is intentionally not used to select the observation.
        expected_inputs = program.get("expected_inputs_by_launch", {}).get(
            str(ordinal), program["expected_inputs"]
        )
        if actual["inputs"] != expected_inputs:
            raise ValueError("Fixed case compiled input signature changed")


def expected_samples(case, source=None):
    """An observation belongs to specific launches, not every launch of the Op."""
    return {
        (p["id"], launch)
        for program in case["programs"]
        if source is None or program_source(case, program) == source
        for p in program["points"]
        for launch in program["launches"]
    }


def summarize(cases, results, manifest_ops):
    expected = {c["id"]: c for c in cases}
    if not expected or len(expected) != len(cases):
        raise ValueError("Expected unique, nonempty fixed cases")
    actual = {}
    for result in results:
        key = result["fixed_case_id"]
        if key not in expected or key in actual or result["op"] != expected[key]["op"]:
            raise ValueError("Unexpected, duplicate or misattributed Op result")
        actual[key] = result
    ops = []
    for op in sorted({c["op"] for c in cases}):
        required = [c["id"] for c in cases if c["op"] == op]
        statuses = {key: actual.get(key, {}).get("status", "not_run") for key in required}
        status = (
            "passed"
            if all(s == "passed" for s in statuses.values())
            else "incomplete"
            if "not_run" in statuses.values()
            else "failed"
        )
        if set(statuses.values()) <= ACCEPTED and "passed_with_variation" in statuses.values():
            status = "passed_with_variation"
        if (
            set(statuses.values()) <= ACCEPTED | {"reference_partial"}
            and "reference_partial" in statuses.values()
        ):
            status = "reference_partial"
        if (
            all(s in ("passed", "comparison_review_required") for s in statuses.values())
            and "comparison_review_required" in statuses.values()
        ):
            status = "comparison_review_required"
        ops.append(dict(op=op, status=status, cases=statuses))
    scope = (
        "All manifest Ops, fixed representative workloads; not every kernel specialization"
        if len(ops) == manifest_ops
        else "Selected fixed Op cases only; not full-repository acceptance"
    )
    return dict(
        schema=1,
        scope=scope,
        manifest_ops=manifest_ops,
        selected_ops=len(ops),
        passed_ops=sum(o["status"] in ACCEPTED for o in ops),
        passed_with_variation_ops=sum(o["status"] == "passed_with_variation" for o in ops),
        partial_reference_ops=sum(o["status"] == "reference_partial" for o in ops),
        selected_cases=len(cases),
        completed_cases=len(actual),
        case_outcomes=dict(Counter(r["status"] for r in actual.values())),
        ops=ops,
    )
