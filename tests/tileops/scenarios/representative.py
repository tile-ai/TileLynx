"""Explicit CPU output oracles for fixed Op cases, independent of dispatch."""


def parameter(spec, name, fallback=None):
    return spec.get("row", {}).get(
        name,
        spec.get("entry", {})
        .get("signature", {})
        .get("params", {})
        .get(name, {})
        .get("default", fallback),
    )


def check(spec, cpu, actual):
    import torch
    from scenarios import rms_norm

    op = spec["op"]
    if op == "RMSNormFwdOp":
        return dict(
            rms_norm.check_output(actual, cpu["x"], cpu.get("weight"), spec["row"]["eps"]),
            oracle="CPU float64 RMSNorm",
        )
    if op == "AbsFwdOp":
        expected, atol, rtol = torch.abs(cpu["input"]), 0.0, 0.0
    elif op == "AddFwdOp":
        expected, atol, rtol = torch.add(cpu["input"], cpu["other"]), 0.0, 0.0
    elif op == "SoftmaxFwdOp":
        expected = torch.softmax(cpu["x"].double(), dim=spec["row"]["dim"]).to(cpu["x"].dtype)
        atol, rtol = 1e-8, 1e-5
    elif op == "GELUFwdOp":
        expected = torch.nn.functional.gelu(
            cpu["input"].double(), approximate=parameter(spec, "approximate", "none")
        ).to(cpu["input"].dtype)
        atol, rtol = 0.016, 0.016
    elif op == "SumFwdOp":
        dtype = parameter(spec, "dtype")
        dtype = cpu["input"].dtype if dtype is None else getattr(torch, dtype)
        expected = torch.sum(
            cpu["input"].double(),
            dim=parameter(spec, "dim"),
            keepdim=parameter(spec, "keepdim", False),
        ).to(dtype)
        atol, rtol = 0.016, 0.016
    elif op == "ArgmaxFwdOp":
        expected = torch.argmax(
            cpu["input"], dim=parameter(spec, "dim"), keepdim=parameter(spec, "keepdim", False)
        )
        atol, rtol = 0.0, 0.0
    elif op == "CumsumFwdOp":
        expected = torch.cumsum(cpu["input"].double(), dim=parameter(spec, "dim", -1)).to(
            cpu["input"].dtype
        )
        atol, rtol = 0.016, 0.016
    elif op == "LayerNormFwdOp":

        def wide(name):
            return None if cpu.get(name) is None else cpu[name].double()

        expected = torch.nn.functional.layer_norm(
            cpu["input"].double(),
            tuple(parameter(spec, "normalized_shape")),
            wide("weight"),
            wide("bias"),
            parameter(spec, "eps", 1e-5),
        ).to(cpu["input"].dtype)
        atol, rtol = 0.016, 0.016
    elif op == "AvgPool2dFwdOp":
        expected = torch.nn.functional.avg_pool2d(
            cpu["input"].double(),
            kernel_size=parameter(spec, "kernel_size"),
            stride=parameter(spec, "stride"),
            padding=parameter(spec, "padding", 0),
            ceil_mode=parameter(spec, "ceil_mode", False),
            count_include_pad=parameter(spec, "count_include_pad", True),
            divisor_override=parameter(spec, "divisor_override"),
        ).to(cpu["input"].dtype)
        atol, rtol = 0.001, 0.001
    elif op == "AdaptiveMaxPool2dFwdOp":
        expected = torch.nn.functional.adaptive_max_pool2d(
            cpu["input"], parameter(spec, "output_size")
        )
        atol, rtol = 0.0, 0.0
    elif op == "GEMMFwdOp":
        a, b = cpu["a"].double(), cpu["b"].double()
        if parameter(spec, "trans_a", False):
            a = a.T
        if parameter(spec, "trans_b", True):
            b = b.T
        expected = (a @ b).to(cpu["a"].dtype)
        atol, rtol = 0.01, 0.01
    else:
        raise ValueError("No explicit output oracle for this fixed case")
    actual = actual.detach().cpu()
    passed = actual.shape == expected.shape and actual.dtype == expected.dtype
    passed = passed and bool(torch.isfinite(actual).all())
    passed = passed and (
        torch.allclose(actual, expected, atol=atol, rtol=rtol)
        if expected.is_floating_point()
        else torch.equal(actual, expected)
    )
    return dict(
        passed=bool(passed),
        oracle="explicit CPU Torch " + op,
        elements=expected.numel(),
        atol=atol,
        rtol=rtol,
        max_abs_error=float((actual.double() - expected.double()).abs().max()),
    )
