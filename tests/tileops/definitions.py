"""Read-only association of constructed PrimFunc bodies with Python definitions."""

from contextlib import contextmanager
from functools import wraps
import inspect
import ast
import textwrap
from pathlib import Path


def _kernel_owner(function):
    """Resolve an externally supplied, single launch macro by its closure identity."""
    from tilelynx.source_analysis.functions import body_nodes, kernel_context
    from tilelynx.source_analysis.control_flow import KERNELS

    candidates = []
    for name, cell in zip(function.__code__.co_freevars, function.__closure__ or ()):
        try:
            value = cell.cell_contents
        except ValueError:
            continue
        if type(value).__name__ != "Macro" or not type(value).__module__.startswith("tilelang."):
            continue
        owner = getattr(value, "orig_func", None)
        if not inspect.isfunction(owner):
            continue
        # Local named calls are already resolved by the lexical function graph.
        # A factory argument can have the same name in a different scope.
        scope = owner.__qualname__.rpartition(".")[0]
        if (
            name == owner.__name__
            and function.__module__ == owner.__module__
            and function.__qualname__.startswith(scope + ".")
        ):
            continue
        tree = ast.parse(textwrap.dedent(inspect.getsource(owner)))
        if any(
            isinstance(n, ast.With)
            and any(kernel_context(i.context_expr, KERNELS) for i in n.items)
            for n in body_nodes(tree.body[0])
        ):
            candidates.append(owner)
    return candidates[0] if len(candidates) == 1 else function


@contextmanager
def track(language, root):
    original = language.prim_func
    definitions = []

    @wraps(original)
    def prim_func(function=None, *args, **kwargs):
        if function is None:
            return lambda f: prim_func(f, *args, **kwargs)
        result = original(function, *args, **kwargs)
        if inspect.isfunction(function) and hasattr(result, "body"):
            function = _kernel_owner(function)
            path = Path(function.__code__.co_filename).resolve()
            if path.is_relative_to(root):
                definitions.append(
                    (
                        result.body,
                        dict(
                            file=path.relative_to(root).as_posix(),
                            decorator_line=function.__code__.co_firstlineno,
                            name=function.__name__,
                        ),
                    )
                )
        return result

    def locate(function):
        # Adding attributes to a PrimFunc creates a new wrapper but retains its
        # body identity. Do not infer identity from a JIT factory's stack frame.
        matches = []
        for body, location in definitions:
            if body.same_as(function.body) and location not in matches:
                matches.append(location)
        return matches[0] if len(matches) == 1 else None

    language.prim_func = prim_func
    try:
        yield locate
    finally:
        language.prim_func = original
