# Unified capture examples

These kernels contain no debugger calls. Validation scripts select source
statements, generate schema 3 monitors and invoke the public CLI. Independent
CPU providers check intermediate values, mutated arguments and outputs.

| Files | Coverage |
| --- | --- |
| kernel.py / run.py / reference.py | Parallel tails, pipelines, groups, 2D CTA/local, dynamic bounds, while/break/continue, negative steps, fragment/shared/global regions and inplace updates |
| advanced_kernel.py / advanced_run.py / advanced_reference.py | Separate readers/participants, pipelined fragments, nested control flow, repeated values, trailing return, helper compilation, aliases and 13 dtypes across scopes |
| pipeline_copy.py / pipeline_copy_reference.py | Three-stage global/shared/fragment pipeline, automatic TMA specialization, active and compile-time inactive points |
| access.py | Element reads/writes, masks, branches, loops, copy ranges and values |
| access_expressions.py | Conditional paths, comparisons, shifts, keyword copy, single-element atomics and address formation |
| runtime_expansion.py / runtime_expansion_reference.py | Symbolic shapes, contiguous/noncontiguous/zero-stride views, keyword arguments and caller stream |
| layouts.py / layouts.json | Shared identity, padding and XOR mappings plus fragment layouts |
| layout_gemm.py / layout_gemm.json | GEMM accumulator values, inferred layout and source/IR evidence |
| writebacks.py | Output writeback discovery and anomalous-coordinate CTA attribution |
| provenance.py | Repeated writes with actual consumers: shared, TMA and fragment |

Run from the repository root in a configured Linux/H200 environment:

```bash
python tests/validate_unified.py --output artifacts/core --sanitizer racecheck
python tests/validate_unified_advanced.py --output artifacts/advanced --sanitizer synccheck
python tests/validate_unified_advanced.py --types --output artifacts/types
python tests/validate_unified_pipeline_copy.py --output artifacts/pipeline-mixed --mode mixed
python tests/validate_source_access.py --output artifacts/source-access --sanitizer racecheck
python tests/validate_runtime_expansion.py --output artifacts/runtime-access
python tests/validate_access_expressions.py --output artifacts/access-expressions
```

Scripts save monitors, capture/analysis artifacts, logs and summaries. Expected
negative cases remain partial or failed; they are not counted as complete
captures. Pipeline copies can acquire extra producer threads; completeness uses
the independently known frontend thread domain, not the post-lowering thread count.

## Layouts and GEMM

```bash
tilelynx run examples/unified/layouts.py \
  --monitor examples/unified/layouts.json --layout --output artifacts/layout-demo \
  -- --kind swizzle
tilelynx report artifacts/layout-demo --output artifacts/layout-report
tilelynx run examples/unified/layout_gemm.py \
  --monitor examples/unified/layout_gemm.json --layout --ir-provenance \
  --output artifacts/gemm-capture
tilelynx report artifacts/gemm-capture --output artifacts/gemm-report
```

Layout kinds are identity, padding and swizzle. Matplotlib is needed for native
plots. The GEMM monitor selects a 4×4 accumulator region after line 25;
update the line if editing the source. The driver checks the final matrix but
does not automatically provide an intermediate reference.

```bash
python tests/validate_layouts.py --output artifacts/layout-validation --extended
python tests/validate_provenance.py --output artifacts/provenance-validation --compare-plain
python tests/validate_writebacks.py --output artifacts/writeback-validation
```

Provenance validation includes shared/TMA/fragment, padding, GEMM and pipeline
cases. `--compare-plain` checks outputs with provenance enabled and disabled.
See the [system design](https://github.com/tile-ai/TileLynx/blob/main/docs/design.md) for interpretation.
