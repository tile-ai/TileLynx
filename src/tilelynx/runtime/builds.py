"""Frontend construction identities, scoped to one capture worker."""

from contextlib import contextmanager
from functools import wraps
import copy

from .. import capture_state

_context = None


@contextmanager
def session(points, instrumented):
    global _context
    if _context is not None:
        raise RuntimeError("nested build registry")
    context = dict(points=points, instrumented=instrumented, builds={}, buffers={})
    _context = context
    try:
        yield context
    finally:
        if "prim_func" in context:
            language, original = context["prim_func"]
            language.prim_func = original
        _context = None


def branch_arm(ids, line, arm):
    # Observe frontend construction without evaluating a predicate or emitting device code.
    for pid in ids:
        seen = capture_state._active[pid].setdefault("frontend_branch_arms", {})
        key = str(line)
        seen[key] = seen.get(key, 0) | (1 << arm)


def _resolve_grid(points, function):
    """Expand local frontend bindings by TIR variable identity, before lowering."""
    if not any("_frontend_grid" in p for p in points):
        return
    from tvm import tirx
    from .parameters import expression

    definitions = {}

    def collect(node):
        if isinstance(node, tirx.Bind):
            definitions[node.var] = node.value

    tirx.stmt_functor.post_order_visit(function.body, collect)
    for point in points:
        grid = point.pop("_frontend_grid", None)
        if grid is not None:
            point["grid"] = [x if type(x) is int else expression(x, definitions) for x in grid]


def _captured_macros(function, macros):
    for cell in getattr(function, "__closure__", None) or ():
        try:
            value = cell.cell_contents
        except ValueError:  # Unbound cell, unrelated to frontend construction.
            continue
        if id(value) in macros:
            yield from macros[id(value)][1]


def macro_body(decorator, ids):
    """Associate an observed macro passed to a separate PrimFunc factory."""

    def decorate(function):
        import tilelang.language as language

        macro = decorator(function)
        if _context is None:
            raise RuntimeError("instrumented source requires a capture build session")
        macros = _context.setdefault("macros", {})
        macros[id(macro)] = (macro, ids)
        if "prim_func" not in _context:
            original = language.prim_func
            _context["prim_func"] = language, original

            @wraps(original)
            def intercept(func=None, *args, **kwargs):
                if func is None:
                    return lambda f: intercept(f, *args, **kwargs)
                selected = set(_captured_macros(func, macros))
                if not selected:
                    return original(func, *args, **kwargs)
                return building(lambda f: original(f, *args, **kwargs), selected)(func)

            language.prim_func = intercept
        return macro

    return decorate


def building(decorator, ids):
    def decorate(function):
        if _context is None:
            raise RuntimeError("instrumented source requires a capture build session")
        points = [copy.deepcopy(p) for p in _context["points"] if p["id"] in ids]
        bindings = {}
        if _context["instrumented"]:
            if capture_state._active is not None:
                raise RuntimeError("nested frontend capture")
            capture_state._active = {p["id"]: p for p in points}
            capture_state._buffers = {}
            try:
                result = decorator(function)
                _resolve_grid(points, result)
                bindings = capture_state.buffer_bindings()
                if any(not p.get("root_built") for p in points):
                    raise RuntimeError("selected lexical kernel root was not built")
            finally:
                capture_state._active = None
                capture_state._buffers = None
        else:
            result = decorator(function)
        build_id = len(_context["builds"])
        # A frontend metadata attribute survives normal jit symbol rewriting;
        # it adds no instruction and is never interpreted from lowered IR.
        result = result.with_attr("tldbg_build_id", build_id)
        _context["builds"][build_id] = copy.deepcopy(points)
        _context["buffers"][build_id] = bindings
        return result

    return decorate
