"""Produce reviewable, frozen source anchors from exact PrimFunc definitions.

This is a planning step. Acceptance never uses this module to choose a point.
"""

import ast
from collections import defaultdict
from inventory import sha
from serialization import encode
from tilelynx.source_analysis.functions import Functions
from tilelynx.source_analysis.control_flow import KERNELS

PRINTABLE = {
    "float16",
    "bfloat16",
    "float32",
    "float64",
    "int8",
    "uint8",
    "int16",
    "uint16",
    "int32",
    "uint32",
    "int64",
    "uint64",
    "bool",
    "float8_e4m3fn",
    "float8_e5m2",
}


def build(root, selected, spec, execution):
    import kernel_entries

    groups = defaultdict(list)
    overrides = {}
    compiled = {c["compile"]: c for c in execution["compiles"]}
    for ordinal, launch in enumerate(execution["launches"]):
        item = compiled[launch["compile"]]
        location = item.get("definition_location")
        explicit = kernel_entries.match(root, selected, item)
        if explicit:
            entry, location = explicit
            overrides[(location["file"], location["decorator_line"], location["name"])] = entry
        if not location:
            raise ValueError("No exact PrimFunc definition recorded; source selection needs review")
        groups[(location["file"], location["decorator_line"], location["name"])].append(
            (ordinal, item)
        )
    if not groups:
        raise ValueError("No TileLang launch")
    declared = kernel_entries.entries(selected)
    if declared and len(overrides) != len(declared):
        raise ValueError("Not every explicit kernel entry executed")
    programs, bindings = [], {}
    for number, ((filename, decorator, name), entries) in enumerate(groups.items()):
        explicit = overrides.get((filename, decorator, name))
        if explicit:
            program, selected_bindings = kernel_entries.program(explicit, entries)
            programs.append(program)
            bindings.update(selected_bindings)
            continue
        path = root / filename
        text = path.read_text(encoding="utf-8")
        graph = Functions(ast.parse(text))
        functions = [
            n
            for n in graph.functions
            if n.name == name
            and min([n.lineno] + [d.lineno for d in n.decorator_list]) == decorator
        ]
        if len(functions) != 1:
            raise ValueError("Recorded PrimFunc definition is ambiguous")
        function = functions[0]
        roots = list(graph.root_functions(function, KERNELS))
        if len(roots) != 1:
            raise ValueError("Source needs an explicit kernel entry adapter")
        owner, kernel, aliases = roots[0]
        root_body = kernel.body
        first = root_body[0]
        parameters = set(aliases.values())
        choices = [
            i
            for i in entries[0][1]["inputs"]
            if i["tensor"]
            and i["dtype"] in PRINTABLE
            and i["name"] in parameters
            and all(i in c["inputs"] for _, c in entries)
        ]
        phase = "before"
        if choices:
            value = choices[0]
            local_name = next(key for key, name in aliases.items() if name == value["name"])
            point = dict(
                line=first.lineno,
                when="before",
                buffer=local_name
                + "["
                + (",".join(["0"] * value["rank"]) if value["rank"] else "()")
                + "]",
                thread=0,
                block=[0, 0, 0],
                loops=[],
            )
        else:
            returned = entries[0][1].get("returned", [])
            choices = [i for i in returned if i["dtype"] in PRINTABLE and i["name"] in parameters]
            if not choices:
                raise ValueError(
                    "No printable input or returned tensor; needs a scalar observation"
                )
            value = choices[0]
            local_name = next(key for key, name in aliases.items() if name == value["name"])
            stores = [
                n
                for n in ast.walk(kernel)
                if isinstance(n, ast.Assign)
                and len(n.targets) == 1
                and isinstance(n.targets[0], ast.Subscript)
                and isinstance(n.targets[0].value, ast.Name)
                and n.targets[0].value.id == local_name
            ]
            if not stores:
                raise ValueError(
                    "Output has no scalar store; choose an explicit completed output observation"
                )
            first = stores[0]
            loops, parent = [], graph.parent[first]
            while parent is not kernel:
                if isinstance(parent, ast.For):
                    if (
                        isinstance(parent.iter, ast.Call)
                        and ast.unparse(parent.iter.func) == "T.Parallel"
                    ):
                        rank = (
                            len(parent.target.elts) if isinstance(parent.target, ast.Tuple) else 1
                        )
                        loops.append(dict(line=parent.lineno, coordinates=[0] * rank))
                    else:
                        loops.append(dict(line=parent.lineno, iteration=1))
                parent = graph.parent[parent]
            point = dict(
                line=first.lineno,
                when="after",
                buffer=ast.unparse(first.targets[0]),
                block=[0, 0, 0],
                loops=list(reversed(loops)),
            )
            phase = "after"
        point_id = f"program{number}_{value['name']}"
        point["id"] = point_id
        bindings[point_id] = {k: value[k] for k in ("parameter_name", "dtype")}
        bindings[point_id]["input_name"] = value["name"]
        bindings[point_id]["phase"] = phase
        programs.append(
            dict(
                source=filename,
                source_sha256=sha(path),
                function=name,
                function_line=function.lineno,
                compiled_function=entries[0][1]["function"],
                observation_function=owner.name,
                observation_function_line=owner.lineno,
                anchors={str(first.lineno): text.splitlines()[first.lineno - 1].strip()},
                expected_inputs=entries[0][1]["inputs"],
                expected_inputs_by_launch={str(n): c["inputs"] for n, c in entries},
                points=[point],
                launches=[n for n, _ in entries],
            )
        )
    return dict(
        id=selected["id"],
        op=selected["op"],
        workload=selected["workload"],
        row_index=selected["row_index"],
        dtype_case=selected["dtype_case"],
        oracle="upstream",
        expected_launches=len(execution["launches"]),
        check="snapshot_bits",
        bindings=bindings,
        programs=programs,
        input_specs=spec["inputs"],
        workload_row=encode(spec["row"]),
        input_device=selected.get("input_device", "cpu"),
        input_budget_bytes=selected.get("input_budget_bytes", 512 * 1024 * 1024),
        timeout_seconds=selected.get("timeout_seconds", 240),
    )
