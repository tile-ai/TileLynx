"""Optional independent Torch oracle. Missing adapters never imply correctness."""


def check(spec, call, cpu, actual):
    import torch
    from scenarios import rms_norm

    if spec.get("scenario") == "fixed-op":
        from scenarios import representative

        return representative.check(spec, cpu, actual)
    if spec["op"] == "RMSNormFwdOp":
        eps = spec["row"].get("eps")
        eps = torch.finfo(torch.float32).eps if eps is None else eps
        return dict(
            rms_norm.check_output(actual, cpu["x"], cpu.get("weight"), eps),
            oracle="CPU float64 RMSNorm",
        )
    api = spec["entry"].get("ref_api", "")
    if not api.startswith(("torch.",)):
        return dict(passed=None, status="reference_unavailable", api=api)
    stochastic = ("rand", "normal", "bernoulli", "multinomial", "dropout", "poisson")
    effects = spec["entry"]["signature"].get("inputs", {})
    if any(word in api.lower() for word in stochastic) or any(
        v.get("mutated") or v.get("write_only") for v in effects.values()
    ):
        return dict(
            passed=None,
            status="reference_unavailable",
            api=api,
            reason="RNG or mutation semantics require an explicit reference adapter",
        )
    # Only direct Torch functions whose declared arguments bind unchanged are attempted.
    try:
        obj = torch
        for part in api.split(".")[1:]:
            if not part.isidentifier() or part.startswith("_"):
                raise ValueError("not a direct public Torch function")
            obj = getattr(obj, part)
        tensors = {n: None if t is None else t.clone() for n, t in cpu.items()}
        args, kwargs = call.signature.forward_arguments(tensors[n] for n in call.signature.inputs)
        kwargs = dict(call.arguments(), **kwargs)
        kwargs.pop("device", None)
        with torch.no_grad():
            expected = obj(*args, **kwargs)
    except Exception as exc:
        return dict(
            passed=None,
            status="reference_unavailable",
            api=api,
            reason=f"{type(exc).__name__}: {exc}",
        )
    a = [actual] if isinstance(actual, torch.Tensor) else list(actual) if actual is not None else []
    b = (
        [expected]
        if isinstance(expected, torch.Tensor)
        else list(expected)
        if expected is not None
        else []
    )
    if not all(isinstance(v, torch.Tensor) or v is None for v in a + b):
        return dict(
            passed=None,
            status="reference_unavailable",
            api=api,
            reason="Non-tensor return requires an adapter",
        )
    declared = [call.specs[name] for name in call.signature.outputs]
    contract = len(b) == len(declared)
    for value, tensor in zip(b, declared):
        contract = contract and (
            (value is None and tensor is None)
            or (
                value is not None
                and tensor is not None
                and tuple(value.shape) == tuple(tensor.shape)
                and str(value.dtype).removeprefix("torch.") == tensor.dtype
            )
        )
    if not contract:
        return dict(
            passed=None,
            status="reference_unavailable",
            api=api,
            reason="Reference return contract differs from manifest; an explicit adapter is required",
        )
    passed, comparisons = len(a) == len(b), []
    for x, y in zip(a, b):
        if x is None or y is None:
            match = x is y
        else:
            x = x.detach().cpu()
            tolerance = (
                0.016 if x.dtype == torch.bfloat16 else 0.001 if x.dtype == torch.float16 else 1e-5
            )
            match = x.shape == y.shape and x.dtype == y.dtype
            match = match and (
                torch.allclose(x, y, atol=tolerance, rtol=tolerance, equal_nan=True)
                if x.is_floating_point() or x.is_complex()
                else torch.equal(x, y)
            )
        comparisons.append(bool(match))
        passed = passed and match
    return dict(passed=bool(passed), oracle=api, comparisons=comparisons)
