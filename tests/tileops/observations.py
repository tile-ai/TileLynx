"""Generic entry-value observation: an existing input element, no collective/barrier."""

import ast

DTYPES = {
    "float16",
    "bfloat16",
    "float32",
    "float64",
    "bool",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
}


def points(source, compiles):
    tree = ast.parse(source.read_text(encoding="utf-8"))
    functions = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef)
        and any(isinstance(d, ast.Attribute) and d.attr == "prim_func" for d in n.decorator_list)
    ]
    result, bindings, groups = [], {}, {}
    for compiled in compiles:
        eligible = [p for p in compiled["inputs"] if p["tensor"] and p["dtype"] in DTYPES]
        if not eligible:
            raise ValueError("no_collectable_input: no supported tensor input in this program")
        signature = [p["name"] for p in compiled["inputs"]]
        candidates = [
            f for f in functions if all(n in [a.arg for a in f.args.args] for n in signature)
        ]
        scopes = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef)
            and any(
                min([n.lineno] + [d.lineno for d in n.decorator_list]) == loc["line"]
                for loc in compiled.get("build_locations", [])
            )
        ]
        scoped = [
            f for f in candidates if any(s.lineno <= f.lineno <= s.end_lineno for s in scopes)
        ]
        if scoped:
            candidates = scoped
        # Factories may declare several variants with the same input signature.
        # The compiled global symbol identifies the variant actually launched.
        named = [f for f in candidates if f.name == compiled.get("function")]
        if named:
            candidates = named
        if len(candidates) != 1:
            raise ValueError(
                f"ambiguous_observation: {len(candidates)} possible prim_func definitions"
            )
        func = candidates[0]
        groups.setdefault(func.lineno, (func, []))[1].append(compiled)
    for func, variants in groups.values():
        # One source insertion must type-check in every observed specialization.
        # Prefer another input when the first one's rank changes between builds.
        eligible = [
            p
            for p in variants[0]["inputs"]
            if p["tensor"]
            and p["dtype"] in DTYPES
            and all(
                any(
                    q["tensor"]
                    and q["dtype"] in DTYPES
                    and (q["name"], q["parameter_name"], q["rank"])
                    == (p["name"], p["parameter_name"], p["rank"])
                    for q in c["inputs"]
                )
                for c in variants
            )
        ]
        if not eligible:
            raise ValueError(
                "no_collectable_input: no supported input has a stable rank across compiled variants"
            )
        param = eligible[0]
        kernels = [
            n
            for n in func.body
            if isinstance(n, ast.With)
            and any(
                isinstance(it.context_expr, ast.Call)
                and isinstance(it.context_expr.func, ast.Attribute)
                and it.context_expr.func.attr == "Kernel"
                for it in n.items
            )
        ]
        if len(kernels) != 1:
            raise ValueError(
                "unsupported_entry: one ordinary T.Kernel root is required for entry sampling"
            )
        expression = (
            param["name"] + "[" + ",".join(["0"] * param["rank"]) + "]"
            if param["rank"]
            else param["name"] + "[()]"
        )
        line = kernels[0].body[0].lineno
        existing = next(
            (p for p in result if p["line"] == line and p["buffer"] == expression), None
        )
        pid = existing["id"] if existing else f"input_{len(result)}"
        if not existing:
            result.append(
                dict(
                    id=pid,
                    line=line,
                    when="before",
                    buffer=expression,
                    thread=0,
                    block=[0, 0, 0],
                    loops=[],
                )
            )
        bindings[pid] = dict(
            name=param["name"], parameter_name=param["parameter_name"], dtype=param["dtype"]
        )
    if len(result) > 8:
        raise ValueError("observation_budget: more than eight distinct entries in this file")
    return dict(schema=3, source=str(source), points=result), bindings
