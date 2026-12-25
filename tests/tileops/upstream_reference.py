"""Use the pinned TileOPs benchmark binder and numerical contract on saved inputs."""

import dataclasses
import sys
from types import SimpleNamespace

from manifest_workloads import map_tensors


def clone(values):
    return map_tensors(values, lambda x: x.detach().clone())


class Invocation:
    def __init__(self, root, name, call, op, tensors):
        sys.path.insert(0, str(root))
        from benchmarks._cases import entry

        factory = entry(name)
        from workloads.calls import call_workload

        self.workload = call_workload(name)(call)
        constructor = {
            n: None if t is None else t.detach().clone()
            for n, t in tensors.items()
            if n not in call.signature.inputs
        }
        if constructor:
            if not isinstance(getattr(self.workload, "tensors", None), dict):
                raise ValueError("Reference needs a constructor tensor adapter")
            self.workload.tensors.update(constructor)
        self.inputs = tuple(tensors[n] for n in call.signature.inputs)
        self.reference_inputs = clone(self.inputs)
        self.evidence = self.workload.verification(*self.reference_inputs)
        case = SimpleNamespace(_call=call, inputs=self.inputs)
        self.implementation = factory.binder(op, case)
        self.name = name
        self.chunk_size = (
            call.params["chunk_size"]
            if name == "DeltaNetChunkFwdOp" and self.evidence.kind == "partial"
            else None
        )
        self.probe_passed = None

    def run(self):
        import torch

        implementation = self.implementation
        if implementation.reset is not None:
            implementation.reset()
        with torch.no_grad():
            probe = getattr(self.evidence, "probe", None)
            if probe is not None:
                if implementation.args is not None:
                    raise ValueError("Statistical probe requires an explicit argument adapter")
                probe_inputs = clone(self.inputs)
                probe(implementation.run, probe_inputs)
                self.probe_passed = True
            return implementation.run(
                *(self.inputs if implementation.args is None else implementation.args)
            )

    def check(self, actual):
        import torch
        from workloads.numerics import compare_outputs, describe

        reference = getattr(self.workload, "ref_program", None)
        result = dict(
            oracle="TileOPs benchmark workload",
            workload=type(self.workload).__name__,
            evidence_kind=self.evidence.kind,
            evidence_description=describe(self.evidence),
            device="cuda",
            passed=False,
        )
        if reference is None or self.evidence.kind not in ("exact", "partial", "custom"):
            return dict(result, status="reference_unavailable_or_partial")
        try:
            # Backward workloads build an independent autograd graph.
            with torch.enable_grad():
                expected_inputs = clone(self.reference_inputs)
                expected = reference(*expected_inputs)
                comparison = compare_outputs(actual, expected, self.evidence)
                controls = []
                for control in self.evidence.controls:
                    inputs = clone(self.reference_inputs)
                    faulty = control.run(reference, inputs)
                    try:
                        compare_outputs(faulty, expected, self.evidence)
                    except AssertionError:
                        controls.append(control.name)
                    else:
                        raise ValueError(f"Negative control {control.name!r} was accepted")
                result["negative_controls"] = controls
            result["comparison"] = dataclasses.asdict(comparison)
            result["checked_outputs_passed"] = comparison.checked_outputs > 0
            result["passed"] = (
                comparison.checked_outputs > 0 and comparison.unchecked_reason is None
            )
            result["status"] = "passed" if result["passed"] else "reference_incomplete"
            if self.evidence.kind == "partial" and result["checked_outputs_passed"]:
                result["passed"] = None  # Checked prefix passed; the complete return is unverified.
            if getattr(self.evidence, "probe", None) is not None:
                result["statistical_probe_passed"] = self.probe_passed is True
                if self.probe_passed is not True:
                    result.update(passed=False, status="statistical_probe_pending")
            if (
                getattr(self, "name", None) == "DeltaNetChunkFwdOp"
                and self.evidence.kind == "partial"
                and result.get("checked_outputs_passed") is True
            ):
                from scenarios.deltanet import supplement

                result = supplement(result, actual, self.reference_inputs, self.chunk_size)
            elif (
                getattr(self, "name", None) == "GLAChunkFwdOp"
                and self.evidence.kind == "partial"
                and result["checked_outputs_passed"] is True
            ):
                from scenarios.gla import supplement

                result = supplement(result, actual, expected)
        except Exception as exc:
            result.update(
                passed=False, status="reference_failed", error=f"{type(exc).__name__}: {exc}"
            )
        return result
