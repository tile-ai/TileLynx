"""Source operation labels and checks backed by explicit scalar observations."""

import ast
import math

from .values import decode, identity
from ..numerics import finite_difference, json_number


def _conversion(expr, target):
    if target is None or not isinstance(expr, ast.Call):
        return None
    order = {"T.cast": ("value", "dtype"), "T.Cast": ("dtype", "value")}.get(ast.unparse(expr.func))
    if (
        not order
        or len(expr.args) + len(expr.keywords) != 2
        or any(isinstance(a, ast.Starred) for a in expr.args)
    ):
        return None
    args = dict(zip(order, expr.args))
    args.update((kw.arg, kw.value) for kw in expr.keywords)
    if args.keys() != {"value", "dtype"}:
        return None
    return dict(
        input=ast.unparse(args["value"]),
        output=ast.unparse(target),
        target_dtype=ast.unparse(args["dtype"]),
    )


def _abs_change(a, b):
    if not (math.isfinite(a) and math.isfinite(b)):
        return None
    return finite_difference(a, b)


def describe(source, line):
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return dict(statement="", calls=[], sensitive=[], conversion=None)
    nodes = [n for n in ast.walk(tree) if isinstance(n, ast.stmt) and n.lineno == line]
    if len(nodes) != 1:
        return dict(statement="", calls=[], sensitive=[], conversion=None)
    statement = nodes[0]
    sensitive, calls = [], []
    for n in ast.walk(statement):
        if isinstance(n, ast.Call):
            name = ast.unparse(n.func)
            calls.append(name)
            if name in {"T.sqrt", "T.rsqrt"} and n.args:
                sensitive.append(
                    dict(
                        kind="sqrt" if name == "T.sqrt" else "rsqrt", operand=ast.unparse(n.args[0])
                    )
                )
        elif isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Div, ast.FloorDiv, ast.Mod)):
            sensitive.append(dict(kind="denominator", operand=ast.unparse(n.right)))
    conversion = None
    if isinstance(statement, (ast.Assign, ast.AnnAssign)):
        target = (
            statement.targets[0]
            if isinstance(statement, ast.Assign) and len(statement.targets) == 1
            else getattr(statement, "target", None)
        )
        conversion = _conversion(statement.value, target)
    return dict(
        statement=ast.get_source_segment(source, statement) or ast.unparse(statement),
        calls=sorted(set(calls)),
        sensitive=sensitive,
        conversion=conversion,
    )


def checks(points, near_zero):
    results = []
    groups = {}
    for point in points:
        groups.setdefault((point["launch"], point["line"]), []).append(point)
    for (launch, line), group in groups.items():
        description = group[0]["operation"]
        for check in description["sensitive"]:
            candidates = [
                p
                for p in group
                if p["mode"] == "value"
                and p["when"] == "before"
                and p["buffer"] == check["operand"]
                and (p["shape"] == [] or p.get("memory") == "local.var")
            ]
            rows = [r for p in candidates for r in p["values"]]

            def suspicious(row):
                v = decode(row["actual"])
                return not math.isfinite(v) or (
                    abs(v) <= near_zero
                    if check["kind"] == "denominator"
                    else v < 0
                    if check["kind"] == "sqrt"
                    else v <= 0
                )

            bad = [r for r in rows if suspicious(r)]
            results.append(
                dict(
                    launch=launch,
                    line=line,
                    **check,
                    status="observed" if rows else "not_collected",
                    samples=len(rows),
                    signals=len(bad),
                    examples=bad[:20],
                    near_zero=near_zero,
                    explanation="Operand risk indicators do not prove that the operation inside a branch executed.",
                )
            )
        conversion = description["conversion"]
        if conversion:
            before = [
                p
                for p in group
                if p["mode"] == "value"
                and p["when"] == "before"
                and p["buffer"] == conversion["input"]
                and (p["shape"] == [] or p.get("memory") == "local.var")
            ]
            after = [
                p
                for p in group
                if p["mode"] == "value"
                and p["when"] == "after"
                and p["buffer"] == conversion["output"]
                and (p["shape"] == [] or p.get("memory") == "local.var")
            ]
            examples, seen, maximum = [], set(), None
            finite_to_inf = nonzero_to_zero = 0
            first_inf = first_zero = None
            # Require one unambiguous before/after observation and exact execution keys.
            if len(before) == len(after) == 1:
                original = {identity(r, point=False): r for r in before[0]["values"]}
                for row in after[0]["values"]:
                    key = identity(row, point=False)
                    if key in original and key not in seen:
                        seen.add(key)
                        a, b = decode(original[key]["actual"]), decode(row["actual"])
                        error = _abs_change(a, b)
                        if error is not None:
                            maximum = error if maximum is None else max(maximum, error)
                        pair = dict(before=original[key], after=row, abs_change=json_number(error))
                        if len(examples) < 20:
                            examples.append(pair)
                        if math.isfinite(a) and math.isinf(b):
                            finite_to_inf += 1
                            first_inf = first_inf or pair
                        if math.isfinite(a) and a != 0 and b == 0:
                            nonzero_to_zero += 1
                            first_zero = first_zero or pair
            results.append(
                dict(
                    launch=launch,
                    line=line,
                    kind="conversion",
                    **conversion,
                    status="observed" if seen else "not_collected",
                    samples=len(seen),
                    input_dtype=before[0]["dtype"] if len(before) == 1 else None,
                    output_dtype=after[0]["dtype"] if len(after) == 1 else None,
                    max_abs_change=maximum,
                    examples=examples,
                    finite_to_inf=finite_to_inf,
                    first_finite_to_inf=first_inf,
                    nonzero_to_zero=nonzero_to_zero,
                    first_nonzero_to_zero=first_zero,
                    explanation=(
                        "The maximum absolute change covers pairs with two finite values. "
                        "Finite values that become infinite and nonzero values that become zero "
                        "are counted separately. These observations do not change the numerical verdict."
                    ),
                )
            )
    return results
