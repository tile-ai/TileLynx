"""Reviewed kernel observations for workloads that cannot use automatic planning.

These entries select source functions and statements explicitly. The manifest
driver still executes the entire Op and its independent upstream reference.
Nothing in this module is imported by the debugger product.
"""

import ast
import copy
import json
from pathlib import Path

from inventory import sha


def entries(selected):
    document = json.loads((Path(__file__).parent / "cases/kernel-entries.json").read_text())
    return document["cases"].get(selected["id"], [])


def match(root, selected, compiled):
    declared = entries(selected)
    matches = [
        e
        for e in declared
        if e["compiled_function"] == compiled["function"]
        and compiled["source_candidates"] == [e["source"]]
    ]
    if len(matches) > 1:
        raise ValueError("Ambiguous explicit kernel entry")
    if not matches:
        if declared:
            raise ValueError("Executed kernel is absent from the explicit entry list")
        return None
    entry = matches[0]
    path = (root / entry["source"]).resolve()
    if not path.is_relative_to(root.resolve()) or sha(path) != entry["source_sha256"]:
        raise ValueError("Explicit kernel source changed")
    function = next(
        (
            n
            for n in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
            if isinstance(n, ast.FunctionDef)
            and n.lineno == entry["function_line"]
            and n.name == entry["function"]
        ),
        None,
    )
    if function is None:
        raise ValueError("Explicit kernel definition is absent")
    location = dict(
        file=entry["source"],
        name=entry["function"],
        decorator_line=min([function.lineno] + [d.lineno for d in function.decorator_list]),
    )
    if compiled.get("definition_location") not in (None, location):
        raise ValueError("Discovered definition conflicts with explicit entry")
    return entry, location


def program(entry, launches):
    """Freeze actual signatures alongside the reviewed source selection."""
    result = copy.deepcopy(entry)
    bindings = result.pop("bindings")
    result.update(
        launches=[n for n, _ in launches],
        expected_inputs=launches[0][1]["inputs"],
        expected_inputs_by_launch={str(n): c["inputs"] for n, c in launches},
    )
    # Resolve each binding against an actual ABI, including output-only kernels.
    for _, compiled in launches:
        parameters = compiled["inputs"] + compiled.get("returned", [])
        for binding in bindings.values():
            matches = [
                p
                for p in parameters
                if p["parameter_name"] == binding["parameter_name"]
                and p["name"] == binding["input_name"]
                and p["dtype"] == binding["dtype"]
            ]
            if len(matches) != 1:
                raise ValueError("Explicit observation ABI binding changed")
    return result, bindings
