"""Discover source write requests; never simulate loops or branch execution."""

import ast
import copy

from ..instrument import Unsupported
from .access import bind_operands, select_with_site, ATOMIC_CALLS, SCALAR_CALLS
from .control_flow import LOOPS, MAX_POINTS, called
from .normalize import normalized

# Calls without the target operand are known not to access a hidden closure.
LOCAL_CALLS = (
    SCALAR_CALLS
    | set(LOOPS)
    | ATOMIC_CALLS
    | {
        "T.Kernel",
        "T.copy",
        "T.gemm",
        "T.fill",
        "T.clear",
        "T.reduce_sum",
        "T.reduce_max",
        "T.reduce_min",
        "T.alloc_shared",
        "T.alloc_fragment",
        "T.alloc_local",
        "T.alloc_var",
        "T.sync_threads",
        "T.ws",
        "T.WarpSpecialize",
        "T.get_thread_binding",
        "T.get_block_binding",
        "T.annotate_layout",
        "T.ceildiv",
        "T.cdiv",
    }
)


def _possible_aliases(nodes, buffer):
    """Follow local bindings conservatively, including forward edges in loops."""
    edges = {}
    for node in nodes:
        if not isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)) or node.value is None:
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        names = {
            n.id
            for t in targets
            for n in ast.walk(t)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
        }
        for source in ast.walk(node.value):
            if isinstance(source, ast.Name):
                edges.setdefault(source.id, set()).update(names)
    aliases, pending = {buffer}, [buffer]
    while pending:
        for name in edges.get(pending.pop(), ()):
            if name not in aliases:
                aliases.add(name)
                pending.append(name)
    return aliases


def _write_sites(nodes, buffer, gap):
    """Inventory possible destinations independently of statement selection."""
    sites = {}
    aliases = _possible_aliases(nodes, buffer)
    for node in nodes:
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store):
            dst = node
        elif isinstance(node, ast.Call) and called(node) in {"T.copy", *ATOMIC_CALLS}:
            copy_call = called(node) == "T.copy"
            try:
                if any(isinstance(a, ast.Starred) for a in node.args):
                    raise Unsupported("unpacked write arguments")
                args = bind_operands(node, ("src", "dst") if copy_call else ("dst", "value"))
            except Unsupported as exc:
                # The destination itself may be hidden in *args or **kwargs.
                gap(node, f"unresolved write operands: {exc}")
                continue
            dst = args[1 if copy_call else 0]
        else:
            continue
        root = dst.value if isinstance(dst, ast.Subscript) else dst
        if isinstance(root, ast.Name) and root.id == buffer:
            sites[dst] = node
        elif any(isinstance(n, ast.Name) and n.id in aliases for n in ast.walk(root)):
            gap(node, "indirect write destination needs a coordinate adapter")
    return sites


def prepare(source, config):
    points = discover(source, config)
    if len(points) > MAX_POINTS:
        raise Unsupported(
            f"{len(points)} points after writeback expansion; maximum is {MAX_POINTS} per capture"
        )
    return points


def discover(source, config):
    """Reconstruct all sites for historical evidence and targeted replay."""
    from .control_flow import prepare as prepare_points

    if config.get("schema") != 3 or set(config) - {
        "schema",
        "source",
        "points",
        "budget",
        "writebacks",
    }:
        raise Unsupported("writebacks require schema 3 configuration")
    requests = config["writebacks"]
    if not isinstance(requests, list) or not requests:
        raise Unsupported("writebacks must be a nonempty list")
    ordinary = dict(config)
    ordinary.pop("writebacks")
    ordinary.setdefault("points", [])
    if not isinstance(ordinary["points"], list):
        raise Unsupported("points must be a list when supplied")
    points = prepare_points(source, ordinary) if ordinary["points"] else []
    tree = normalized(source)
    parents = {c: n for n in ast.walk(tree) for c in ast.iter_child_nodes(n)}
    used = {p["id"] for p in points}
    seen = set()
    for ti, request in enumerate(requests):
        if (
            not isinstance(request, dict)
            or set(request) != {"kernel", "buffer"}
            or any(not isinstance(v, str) or not v.isidentifier() for v in request.values())
        ):
            raise Unsupported("writeback target needs kernel and buffer identifiers")
        name, buffer = request["kernel"], request["buffer"]
        if (name, buffer) in seen:
            raise Unsupported("duplicate writeback target")
        seen.add((name, buffer))
        functions = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name]
        if len(functions) != 1:
            raise Unsupported("writeback kernel name must identify exactly one source function")
        function = functions[0]
        args = [*function.args.posonlyargs, *function.args.args, *function.args.kwonlyargs]
        if buffer not in [a.arg for a in args]:
            raise Unsupported("writeback buffer must be a kernel parameter")
        nodes, gaps = [], []

        def gap(node, reason):
            item = dict(line=getattr(node, "lineno", function.lineno), reason=reason)
            if item not in gaps:
                gaps.append(item)

        def descend(node):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
                if any(isinstance(x, ast.Name) and x.id == buffer for x in ast.walk(node)):
                    gap(node, "nested scope may capture target buffer")
                return
            nodes.append(node)
            for child in ast.iter_child_nodes(node):
                descend(child)

        for stmt in function.body:
            descend(stmt)

        def expression_parent(node):
            parent = parents.get(node)
            return parents.get(parent) if isinstance(parent, ast.keyword) else parent

        for node in nodes:
            # BufferLoad.buffer can export the target even after the load has
            # been saved in another variable. We do not track such aliases.
            if isinstance(node, ast.Attribute) and node.attr == "buffer":
                gap(node, "buffer handle extraction requires alias analysis")
            if isinstance(node, ast.Call):
                call = called(node)
                if call not in LOCAL_CALLS:
                    gap(node, "unadapted call may write through operands or closure: " + call)
                elif call not in {"T.copy", *ATOMIC_CALLS} and any(
                    isinstance(n, ast.Name) and n.id == buffer
                    for a in [*node.args, *(k.value for k in node.keywords)]
                    for n in ast.walk(a)
                ):
                    # Scalar expressions may consume element reads, not buffer handles.
                    if call not in SCALAR_CALLS:
                        gap(node, "target operand in an unadapted write operation: " + call)
            if isinstance(node, ast.Name) and node.id == buffer:
                parent = expression_parent(node)
                if isinstance(parent, ast.Subscript) and parent.value is node:
                    if (
                        any(isinstance(n, ast.Slice) for n in ast.walk(parent))
                        and called(expression_parent(parent)) != "T.copy"
                    ):
                        gap(node, "target view/alias requires a coordinate adapter")
                elif isinstance(parent, ast.Call) and called(parent) == "T.copy":
                    pass
                elif isinstance(parent, ast.Attribute) and parent.attr in {"shape", "dtype"}:
                    pass
                else:
                    gap(node, "target handle escapes or is rebound")
        pending = _write_sites(nodes, buffer, gap)
        generated = []
        for node in sorted(
            (
                n
                for n in nodes
                if isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Expr))
            ),
            key=lambda n: (n.lineno, n.col_offset),
        ):
            if not any(isinstance(n, ast.Name) and n.id == buffer for n in ast.walk(node)):
                continue
            for role in ("write", "read_write"):
                occurrence = 0
                while True:
                    pid = f"WB{ti}L{node.lineno}N{len(generated)}"
                    while pid in used:
                        pid += "_"
                    spec = dict(
                        id=pid,
                        line=node.lineno,
                        when="before",
                        mode="access",
                        buffer=buffer,
                        operation=role,
                        occurrence=occurrence,
                        block="all",
                        loops=[],
                    )
                    try:
                        _, site = select_with_site(node, spec)
                    except Unsupported as exc:
                        if "no matching source access" not in str(
                            exc
                        ) and "occurrence outside" not in str(exc):
                            gap(node, str(exc))
                        break
                    try:
                        prepared = prepare_points(
                            source, dict(ordinary, points=[spec]), _writeback=True
                        )[0]
                    except Unsupported as exc:
                        gap(node, str(exc))
                    else:
                        pending.pop(site, None)
                        used.add(pid)
                        generated.append(prepared)
                    occurrence += 1
        for site in pending.values():
            gap(site, "possible write has no matching observation point")
        if not generated:
            raise Unsupported(f"no supported writeback for {name}.{buffer}; gaps: {gaps}")
        for p in generated:
            p["writeback"] = dict(
                target=ti,
                kernel=name,
                buffer=buffer,
                function_line=function.lineno,
                parameter_hint=[a.arg for a in args].index(buffer),
                discovery="incomplete" if gaps else "complete",
                gaps=copy.deepcopy(gaps),
            )
        points.extend(generated)
    return points
