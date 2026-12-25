"""Separate capture fidelity, reference coverage and cross-run diagnostics.

Acceptance establishes the declared observations and output oracle. It does not
establish bitwise equivalence of independent runs or absence of timing effects.
"""

ACCEPTED = {"passed", "passed_with_variation"}


def reference_status(oracle):
    comparison = oracle.get("comparison")
    if comparison is not None and (
        type(comparison.get("checked_outputs")) is not int
        or type(comparison.get("total_outputs")) is not int
    ):
        return "failed"
    if oracle.get("passed") is True:
        if comparison is not None:
            checked, total = comparison["checked_outputs"], comparison["total_outputs"]
            # Upstream counts tensor-bearing top-level outputs, whereas total
            # includes scalar/None slots. Exact/Custom compare the complete
            # structure before their numerical validator can succeed.
            complete = oracle.get("evidence_kind") in ("exact", "custom")
            if (
                not 0 < checked <= total
                or comparison.get("unchecked_reason") is not None
                or oracle.get("evidence_kind") == "partial"
                or not complete
                and checked != total
            ):
                return "failed"
        return "complete"
    if (
        oracle.get("status") == "reference_incomplete"
        and oracle.get("checked_outputs_passed") is True
        and comparison
        and 0 < comparison.get("checked_outputs", 0) < comparison.get("total_outputs", 0)
        and comparison.get("unchecked_reason")
    ):
        return "partial"
    return "failed"


def classify(check, references):
    if check.get("passed") is not True or set(references) != {"baseline", "instrumented"}:
        raise ValueError("Capture fidelity and both execution references are required")
    scopes = {mode: reference_status(oracle) for mode, oracle in references.items()}
    if "failed" in scopes.values():
        raise ValueError("An output reference failed or established no checked outputs")
    comparison = check.get("cross_run", {})
    if comparison.get("status") not in {"identical", "different"}:
        raise ValueError("Missing or invalid cross-run diagnostic")
    status = (
        "reference_partial"
        if "partial" in scopes.values()
        else "passed_with_variation"
        if comparison["status"] == "different"
        else "passed"
    )
    return status, dict(
        schema=1,
        capture_fidelity="passed",
        reference_coverage=scopes,
        cross_run=comparison["status"],
        insertion_effect=comparison.get("insertion_effect"),
        contract="Exact selected samples from the same execution and declared independent output references",
        unclaimed="Bitwise run equivalence, all intermediate semantics, performance neutrality or causal attribution of variation",
    )
