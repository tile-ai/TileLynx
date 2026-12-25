"""Independent CPU oracle for the ungated chunk forward's saved intermediates.

The equations match the upstream prepare/compute reference formulas. Batched
float64 triangular solves avoid the kernel's low-precision Neumann expansion.
This supplements a missing output oracle in the test harness, not the debugger.
"""

NAMES = ("S", "Aw", "Au", "w", "u")


def reference(q, k, v, beta, chunk_size):
    import torch

    if (
        q.ndim != 4
        or k.shape != q.shape
        or v.shape[:3] != q.shape[:3]
        or beta.shape != q.shape[:3]
        or type(chunk_size) is not int
        or chunk_size <= 0
        or q.shape[2] % chunk_size
    ):
        raise ValueError("Invalid ungated chunk reference shapes")
    if q.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("Unsupported DeltaNet reference dtype")
    if any(x.dtype != q.dtype or not torch.isfinite(x).all() for x in (q, k, v, beta)):
        raise ValueError("Reference requires finite same-dtype inputs")
    b, h, length, dk = q.shape
    dv, c = v.shape[-1], chunk_size
    kk = k.detach().cpu().double().reshape(b, h, -1, c, dk)
    vv = v.detach().cpu().double().reshape(b, h, -1, c, dv)
    bb = beta.detach().cpu().double().reshape(b, h, -1, c, 1)
    eye = torch.eye(c, dtype=torch.float64).expand(b, h, length // c, c, c)
    a = eye + torch.tril(bb * (kk @ kk.transpose(-2, -1)), diagonal=-1)
    inverse = torch.linalg.solve_triangular(a, eye, upper=False, unitriangular=True)
    w, u = inverse @ (bb * kk), inverse @ (bb * vv)
    state = torch.zeros(b, h, dk, dv, dtype=torch.float64)
    states = [state]
    for index in range(length // c):
        residual = u[:, :, index] - w[:, :, index] @ state
        state = state + kk[:, :, index].transpose(-2, -1) @ residual
        states.append(state)
    inverse = inverse.reshape(b, h, length, c)
    return dict(
        S=torch.stack(states, dim=2),
        Aw=inverse,
        Au=inverse.clone(),
        w=w.reshape(b, h, length, dk),
        u=u.reshape(b, h, length, dv),
    )


def compare(actual, expected, dtype):
    import torch

    if not isinstance(actual, (tuple, list)) or len(actual) != 6:
        raise ValueError("DeltaNet must return (o, S, Aw, Au, w, u)")
    # A declared, scale-aware test tolerance, not a formal roundoff bound.
    # BF16/FP16 intermediates feed S even though S itself is stored in FP32.
    relative = max(torch.finfo(dtype).eps, 32 * torch.finfo(torch.float32).eps)

    def errors(name, got, ref):
        scale = float(ref.square().mean().sqrt()) if ref.numel() else 0.0
        peak = float(ref.abs().max()) if ref.numel() else 0.0
        delta = got - ref
        rmse = float(delta.square().mean().sqrt()) if ref.numel() else 0.0
        maximum = float(delta.abs().max()) if ref.numel() else 0.0
        # Signal-scaled L2 and infinity bounds avoid singular relative errors
        # at cancellations, while rejecting both broad and localized faults.
        if rmse > relative * scale or maximum > 2 * relative * peak:
            raise ValueError(f"{name}: independent intermediate reference mismatch")
        return dict(
            max_abs_error=maximum,
            rmse=rmse,
            reference_rms=scale,
            reference_peak=peak,
            max_abs_error_limit=2 * relative * peak,
            relative_rmse_limit=relative,
        )

    metrics = {}
    for name, value in zip(NAMES, actual[1:], strict=True):
        ref = expected[name]
        if not torch.isfinite(ref).all():
            raise ValueError(f"{name}: non-finite reference")
        wanted_dtype = torch.float32 if name == "S" else dtype
        if (
            not isinstance(value, torch.Tensor)
            or value.shape != ref.shape
            or value.dtype != wanted_dtype
        ):
            raise ValueError(f"{name}: output shape/dtype differs")
        got = value.detach().cpu().double()
        if not torch.isfinite(got).all():
            raise ValueError(f"{name}: non-finite output")
        shape = list(ref.shape)
        if name in ("Aw", "Au"):
            c = ref.shape[-1]
            mask = torch.tril(torch.ones(c, c, dtype=torch.bool), diagonal=-1)
            got = got.reshape(*shape[:2], -1, c, c)[..., mask]
            ref = ref.reshape(*shape[:2], -1, c, c)[..., mask]
        metrics[name] = dict(errors(name, got, ref), shape=shape, dtype=str(wanted_dtype))
        if name == "S":
            metrics[name]["boundaries"] = [
                errors(f"S[{i}]", got[:, :, i], ref[:, :, i]) for i in range(ref.shape[2])
            ]
    s, aw, au, _, _ = actual[1:]
    if bool(s[:, :, 0].count_nonzero()):
        raise ValueError("S: initial state must be zero")
    c = aw.shape[-1]
    blocks = aw.reshape(*aw.shape[:2], -1, c, c)
    if (
        not torch.equal(aw, au)
        or bool(torch.triu(blocks, diagonal=1).count_nonzero())
        or not bool((blocks.diagonal(dim1=-2, dim2=-1) == 1).all())
    ):
        raise ValueError("Aw/Au: inverse structure differs")
    return metrics


def supplement(upstream, actual, inputs, chunk_size):
    """Keep the upstream o oracle mandatory; establish the remaining five outputs."""
    import torch

    if not (
        upstream.get("status") == "reference_incomplete"
        and upstream.get("evidence_kind") == "partial"
        and upstream.get("checked_outputs_passed") is True
        and upstream.get("comparison", {}).get("checked_outputs") == 1
        and upstream["comparison"].get("total_outputs") == 6
    ):
        raise ValueError("Supplement requires a passed upstream output-prefix oracle")
    expected = reference(*inputs, chunk_size)
    metrics = compare(actual, expected, inputs[0].dtype)
    controls = []
    for index, name in enumerate(NAMES, 1):
        faulty = list(actual)
        faulty[index] = torch.zeros_like(actual[index])
        # Each tensor must be checked independently; no reused baseline values.
        try:
            compare(faulty, expected, inputs[0].dtype)
        except ValueError:
            controls.append("zero-" + name)
        else:
            # Degenerate zero inputs may legitimately produce a zero buffer.
            faulty[index] = torch.ones_like(actual[index])
            try:
                compare(faulty, expected, inputs[0].dtype)
            except ValueError:
                controls.append("ones-" + name)
            else:
                raise ValueError(f"{name}: negative control accepted")
    return dict(
        oracle="TileOPs o oracle + CPU float64 DeltaNet intermediates",
        passed=True,
        status="passed",
        evidence_kind="custom",
        device="cuda + cpu",
        upstream_reference=upstream,
        intermediate_reference=metrics,
        negative_controls=controls,
        comparison=dict(
            checked_outputs=6,
            total_outputs=6,
            unchecked_reason=None,
            max_abs_err=max(
                upstream["comparison"]["max_abs_err"],
                max(v["max_abs_error"] for v in metrics.values()),
            ),
        ),
    )
