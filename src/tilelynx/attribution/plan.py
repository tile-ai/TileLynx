"""Build a private sibling of a single source PrimFunc without modifying the driver."""

import ast
import copy
import math

from ..instrument import Unsupported
from ..source_analysis.access import companion
from ..source_analysis.control_flow import called
from ..source_analysis.writebacks import discover
from ..source_analysis.normalize import normalized


def _loop(node, scope):
    # Bound all arrivals, including misses, before issuing any device atomics.
    if node.iter.keywords or not all(
        isinstance(v, ast.Constant) and type(v.value) is int for v in node.iter.args
    ):
        raise Unsupported("targeted writeback requires constant positional loop bounds")
    args = [v.value for v in node.iter.args]
    if any(not 0 <= v < 2**31 for v in args):
        raise Unsupported("loop bounds must be nonnegative int32")
    if scope["kind"] == "parallel":
        if len(args) != len(scope["names"]):
            raise Unsupported("parallel coordinates need one extent per axis")
        return math.prod(args), "0", dict(parallel=args)
    if not 1 <= len(args) <= 3 or (len(args) == 3 and not args[2]):
        raise Unsupported("unsupported serial loop bounds")
    domain = range(*args)
    ordinal = f"(({scope['names'][0]} - {domain.start}) // {domain.step} + 1)"
    return len(domain), ordinal, dict(serial=args)


def prepare_plan(source, source_path, roots, parameter, query, capacity):
    if not 1 <= capacity <= 65536 or not 1 <= len(query) <= 8:
        raise Unsupported("capacity must be 1..65536 and output rank 1..8")
    tree = normalized(source)
    functions = [
        f
        for f in ast.walk(tree)
        if isinstance(f, ast.FunctionDef)
        and any(isinstance(n, ast.With) and n.lineno in roots for n in ast.walk(f))
        and any(ast.unparse(d) == "T.prim_func" for d in f.decorator_list)
    ]
    if len(roots) != 1 or len(functions) != 1:
        raise Unsupported("select a capture with an ordinary point in one explicit T.prim_func")
    (function,) = functions
    args = function.args
    if (
        len(function.decorator_list) != 1
        or args.vararg
        or args.kwarg
        or args.kwonlyargs
        or args.defaults
        or args.posonlyargs
        or not 0 <= parameter < len(args.args)
    ):
        raise Unsupported("targeted replay needs an unambiguous positional PrimFunc signature")
    kernels = [
        n
        for n in ast.walk(function)
        if isinstance(n, ast.With)
        and any(called(item.context_expr) in {"T.Kernel", "T.ClusterKernel"} for item in n.items)
    ]
    if (
        len(kernels) != 1
        or kernels[0].lineno not in roots
        or kernels[0] not in function.body
        or called(kernels[0].items[0].context_expr) != "T.Kernel"
    ):
        raise Unsupported("targeted replay needs one top-level T.Kernel")
    target = args.args[parameter].arg
    points = discover(
        source,
        dict(
            schema=3,
            source=source_path,
            points=[],
            writebacks=[dict(kernel=function.name, buffer=target)],
        ),
    )
    loops = {n.lineno: n for n in ast.walk(function) if isinstance(n, ast.For)}
    for p in points:
        if p["writeback"]["gaps"]:
            raise Unsupported(f"unresolved writes: {p['writeback']['gaps']}")
        if p["kernel_line"] not in roots or any(
            s["kind"] in {"group", "pipeline", "while"} for s in p["scopes"]
        ):
            raise Unsupported("unsupported writeback execution scope")
        p.update(arrivals=1, loop_names=[], loop_ordinals=[], loop_bounds=[])
        for s in p["scopes"]:
            if s["kind"] == "branch":
                continue
            count, ordinal, bounds = _loop(loops[s["line"]], s)
            if set(s["names"]).intersection(p["loop_names"]):
                raise Unsupported("shadowed loop coordinate in targeted writeback")
            p["arrivals"] *= count
            p["loop_names"].extend(s["names"])
            p["loop_ordinals"].append(ordinal)
            p["loop_bounds"].append(bounds)
        if p["arrivals"] >= 2**63:
            raise Unsupported("visit counter could overflow")
    width = 9 + 2 * len(query) + max(p["coordinate_count"] + p["ordinal_count"] for p in points)
    return dict(
        kernel=function.name,
        line=function.lineno,
        parameter=parameter,
        query=query,
        capacity=capacity,
        width=width,
        points=points,
    )


def pure_output(source, plan, parameter=None):
    """An auto-allocated buffer may occur only as a direct copy destination."""
    from ..source_analysis.access import bind_operands

    (fn,) = [
        n
        for n in ast.walk(normalized(source))
        if isinstance(n, ast.FunctionDef) and n.lineno == plan["line"]
    ]
    name = fn.args.args[plan["parameter"] if parameter is None else parameter].arg
    uses = [n for n in ast.walk(fn) if isinstance(n, ast.Name) and n.id == name]
    if len(uses) != 1:
        return False
    (root,) = [
        n
        for n in fn.body
        if isinstance(n, ast.With) and n.lineno == plan["points"][0]["kernel_line"]
    ]
    for stmt in root.body:
        if isinstance(stmt, ast.Expr) and called(stmt.value) == "T.copy":
            _, dst = bind_operands(stmt.value, ("src", "dst"))
            if (dst.value if isinstance(dst, ast.Subscript) else dst) is uses[0]:
                return True
    return False


def stage(source, baseline, plan):
    """Keep the ordinary build and register its private counterpart by build ID."""
    tree = ast.parse(baseline)
    (fn,) = [
        n
        for n in ast.walk(normalized(source))
        if isinstance(n, ast.FunctionDef) and n.lineno == plan["line"]
    ]
    points = plan["points"]
    prefix = points[0]["prefix"] + "_target"
    control, records = prefix + "_control", prefix + "_records"
    fn.name = prefix + "_kernel"
    fn.decorator_list = [
        ast.parse(f"{prefix}_register({plan['kernel']}, T.prim_func)", mode="eval").body
    ]
    for name, shape in ((control, (3,)), (records, (plan["capacity"], plan["width"]))):
        annotation = ast.parse(f"T.Tensor({shape!r}, 'int64')", mode="eval").body
        fn.args.args.append(ast.arg(arg=name, annotation=annotation))

    def counter(i):
        return f"{prefix}_visit{i}"

    class Insert(ast.NodeTransformer):
        def visit_With(self, node):
            self.generic_visit(node)
            if node.lineno == points[0]["kernel_line"]:
                kernel = node.items[0].context_expr
                prelude = next((k for k in kernel.keywords if k.arg == "prelude"), None)
                value = ast.Call(
                    func=ast.Name(id=prefix + "_prelude", ctx=ast.Load()),
                    args=[prelude.value] if prelude else [],
                    keywords=[],
                )
                if prelude:
                    prelude.value = value
                else:
                    kernel.keywords.append(ast.keyword(arg="prelude", value=value))
                first = [f"{prefix}_begin({control})"]
                first += [f"{counter(i)} = {prefix}_counter()" for i in range(len(points))]
                node.body[:0] = ast.parse("\n".join(first)).body
            return node

        def visit(self, node):
            result = super().visit(node)
            if not isinstance(node, ast.stmt):
                return result
            before = []
            for i, p in enumerate(points):
                if p["line"] != node.lineno:
                    continue
                spec = p["access_spec"]
                other = companion(spec)
                coords = "".join(f", {v}" for v in p["loop_names"] + p["loop_ordinals"])
                before += ast.parse(
                    f"{prefix}_observe({control}, {records}, {counter(i)}, {i}, "
                    f"{spec['expression']}, {other}, {spec['predicate']}{coords})"
                ).body
            return before + [result] if before else result

    sibling = Insert().visit(copy.deepcopy(fn))

    class Pair(ast.NodeTransformer):
        def visit_FunctionDef(self, node):
            if node.name == plan["kernel"]:
                return [node, sibling]
            return self.generic_visit(node)

    tree = Pair().visit(tree)
    imports = ast.parse(
        f"from tilelynx.attribution.emit import register as {prefix}_register, "
        f"begin as {prefix}_begin, counter as {prefix}_counter, observe as {prefix}_observe\n"
        f"from tilelynx.emitters.thread_domains import with_prelude as {prefix}_prelude"
    ).body
    pos = int(
        bool(
            tree.body
            and isinstance(tree.body[0], ast.Expr)
            and isinstance(tree.body[0].value, ast.Constant)
        )
    )
    while (
        pos < len(tree.body)
        and isinstance(tree.body[pos], ast.ImportFrom)
        and tree.body[pos].module == "__future__"
    ):
        pos += 1
    tree.body[pos:pos] = imports
    return ast.unparse(ast.fix_missing_locations(tree)) + "\n"
