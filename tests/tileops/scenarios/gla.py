"""Complete the benchmark prefix using the states returned by TileOPs' Torch oracle."""


def supplement(upstream, actual, expected):
    import torch

    prefix = upstream.get("comparison", {})
    if not (
        upstream.get("status") == "reference_incomplete"
        and upstream.get("evidence_kind") == "partial"
        and upstream.get("checked_outputs_passed") is True
        and prefix.get("checked_outputs") == 2
        and prefix.get("total_outputs") == 3
        and len(actual) == len(expected) == 3
    ):
        raise ValueError("GLA requires a verified two-output prefix and reference chunk states")

    state, wanted = actual[2], expected[2]
    if (
        state.ndim != 5
        or state.shape != wanted.shape
        or state.shape[1] < 2
        or state.dtype != torch.float32
        or wanted.dtype != torch.float32
        or not torch.isfinite(state).all()
        or not torch.isfinite(wanted).all()
    ):
        raise ValueError("GLA chunk state contract changed")
    atol, rtol = 1e-4, 1e-2
    torch.testing.assert_close(state, wanted, atol=atol, rtol=rtol)
    errors = (state - wanted).abs().amax(dim=(0, 2, 3, 4)).tolist()
    return dict(
        oracle="TileOPs GLA output prefix and Torch chunk states",
        passed=True,
        status="passed",
        evidence_kind="custom",
        device=upstream["device"],
        upstream_reference=upstream,
        negative_controls=upstream.get("negative_controls", []),
        chunk_states=dict(
            atol=atol, rtol=rtol, shape=list(state.shape), max_abs_by_boundary=errors
        ),
        comparison=dict(
            checked_outputs=3,
            total_outputs=3,
            unchecked_reason=None,
            max_abs_err=max(prefix["max_abs_err"], max(errors)),
        ),
    )
