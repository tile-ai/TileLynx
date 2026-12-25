"""An explicit test oracle/observation for one manifest RMSNorm workload.

This is a test scenario, not a product admission rule or automatic oracle.
"""

import ast

OP = "RMSNormFwdOp"
WORKLOAD = "llama-8b-decode"
DTYPE_CASE = {"T": "bfloat16"}
ATOL, RTOL = 0.016, 0.016


def monitor(source):
    """Select the thread-local inverse RMS after the held-row reduction."""
    tree = ast.parse(source.read_text(encoding="utf-8"))
    anchors = [
        node
        for factory in tree.body
        if isinstance(factory, ast.FunctionDef) and factory.name == "_held_row"
        for node in ast.walk(factory)
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and ast.unparse(node.targets[0]) == "part[0]"
        and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) == "T.rsqrt"
    ]
    if len(anchors) != 1:
        raise ValueError("RMSNorm reciprocal RMS anchor is absent or ambiguous")
    return dict(
        schema=3,
        source=str(source),
        points=[
            dict(
                id="rrms",
                line=anchors[0].lineno,
                when="after",
                buffer="part[0]",
                block=[0, 0, 0],
                loops=[],
                thread=0,
            )
        ],
    )


def expected(x, weight, eps):
    import torch

    # CPU float64 oracle; independent from the TileLang implementation.
    wide = x.detach().cpu().double()
    rrms = torch.rsqrt(wide.square().mean(-1, keepdim=True) + eps)
    result = wide * rrms
    if weight is not None:
        result = result * weight.detach().cpu().double()
    return rrms, result.to(x.dtype)


def check_output(actual, x, weight, eps):
    import torch

    _, wanted = expected(x, weight, eps)
    actual = actual.detach().cpu()
    passed = actual.shape == wanted.shape and actual.dtype == wanted.dtype
    passed = (
        passed
        and bool(torch.isfinite(actual).all())
        and torch.allclose(actual, wanted, atol=ATOL, rtol=RTOL)
    )
    return dict(
        passed=bool(passed),
        elements=wanted.numel(),
        atol=ATOL,
        rtol=RTOL,
        max_abs_error=float((actual.double() - wanted.double()).abs().max()),
    )


def reference(inputs, points, eps):
    x, weight = inputs
    rrms, output = expected(x, weight, eps)
    if len(points) != 1 or points[0]["id"] != "rrms":
        raise ValueError("Unexpected observation in RMSNorm scenario")
    observation = dict(
        schema=3,
        key="logical",
        dtype="float32",
        atol=1e-5,
        rtol=1e-5,
        samples=[dict(coordinates=[], ordinals=[], index=0, value=float(rrms[0, 0]))],
    )
    return dict(
        points={"rrms": observation},
        arguments_after=[dict(tensor=t.clone(), atol=0, rtol=0) for t in inputs],
        outputs=[dict(tensor=output, atol=ATOL, rtol=RTOL)],
    )
