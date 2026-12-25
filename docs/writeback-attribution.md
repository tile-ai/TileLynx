# Output coordinates to writeback CTAs

This module matches anomalous logical output coordinates to runtime source
writeback requests and their CTAs. It does not infer the last writer from printf
order or identify where a numeric error first arose.

Use [targeted replay](#targeted-replay) when the grid is too large to log every
write or a capture has only ordinary observation points. Use the configuration
below to collect requests in the original instrumented launch.

## Configuration

```json
{
  "schema": 3, "source": "kernel.py", "points": [], "budget": 65536,
  "writebacks": [{"kernel": "main", "buffer": "C"}]
}
```

The function containing `T.Kernel` must be uniquely named; the buffer must be a
parameter. Regular points can coexist. Supported copy destinations, element
assignments/augmented assignments and single-element atomics generate access
points across all CTAs and arriving frontend threads. Users need not select
writeback line numbers. The eight-point limit includes generated points.

```bash
tilelynx run driver.py --source kernel.py --monitor monitor.json --output capture
tilelynx locate capture --launch 0 --list-targets
tilelynx locate capture --launch 0 --target output:0 \
  --reference expected.json --output result-check
tilelynx report capture --location result-check --output combined-report
```

## Targeted replay

Start with an ordinary schema 3 observation in the target kernel. The example
copies a 4096 × 4096 tensor twice on a nondefault stream. Launch 1 contains a
NaN. Its 65,536 CTAs would require 8,388,608 end markers at 128 threads per CTA
under the full writeback protocol. The ordinary monitor selects one CTA.

```bash
tilelynx run examples/unified/targeted_copy.py \
  --monitor examples/unified/targeted_copy.json --output capture
# Expected exit code 2 for the injected NaN.
tilelynx locate capture --launch 1 --target output:0 --output check
tilelynx attribute capture --location check \
  --driver examples/unified/targeted_copy.py --coordinate 4095 2051 \
  --capacity 64 --output replay
tilelynx report capture --location check --attribution replay --output report
```

The query hits one copy at line 13 in CTA `[128,255,0]`. Its logical origin is
`[4080,2048]` and its extent is `[16,16]`. The recording thread represents
the CTA for this uniform copy. It need not own the physical store.

**Only replay trusted, repeatable drivers.** The command executes the entire
driver again, including earlier and later launches and external side effects.
Supply the original `--source` if it differs from the driver and repeat any
driver arguments after `--`. Only the selected launch uses a private kernel
with extra device buffers. The worker checks the driver and source, launch
sequence, compiler configuration, baseline CUDA, runtime environment, tensor
contents and metadata, scalar inputs and launch domain. It checks input hashes
before the selected launch. Seed random inputs and initialize in-place targets.

Each invocation selects one zero-based logical coordinate from `errors.jsonl`.
Omit `--coordinate` for the first recorded anomaly. Repeat `--attribution` with
separate output directories for multiple queries. The original diagnosis stays
unchanged. Offline report generation verifies the replay against the matching
capture and location without running the driver.

Read the two results in `attribution.json` independently.

| Field | Interpretation |
| --- | --- |
| `reproduction` | `exact` means the anomaly recurred with identical bits. `variant` means it still fails the original check with different bits. `not_reproduced` means the replay value passed. Only the selected element is compared. |
| `writes.status` | `unique_cta`, `multiple_ctas`, `atomic_contributors` and `no_observed_writer` describe complete logs of supported source requests **during replay**. `truncated` retains partial candidates without a uniqueness claim. |

Exit code 3 indicates truncation or a non-reproduced anomaly. Invalid inputs
and worker failures return a nonzero error without a verified attribution.
Worker failures leave `failure.json` in the replay directory. A matching value
cannot prove that the original launch used the same writer or schedule.

The device records an execution marker, a 64-bit hit count and an overflow flag.
Only hits reserve slots. The buffer size in bytes is
`8 × (3 + capacity × (9 + 2 × rank + max_loop_fields))`, where loop fields count
coordinates and ordinals at a site. Capacity is 1–65,536 (default 64). This
bounds the device log, while driver execution and input hashing still scale with
the workload. The ordinary capture retains its own snapshot and record budgets.

Targeted replay supports one explicit `@T.prim_func` with one direct
`T.Kernel`, a non-overlapping global parameter of rank 1–8, and discoverable
copies, element writes or scalar atomics. Constant positional loop bounds and runtime
branches are supported. Use an explicit initialized target for conditional
writes and accumulators. Every automatically allocated result, including any
auxiliary output, must be a single unconditional copy destination. Pass the
decorated PrimFunc directly to the compiler. Driver-side IR transformations
cannot be reproduced on the private sibling. Ambiguous aliases, unresolved sites, unbounded
loops, pipeline and warp-group write scopes are rejected.

For both protocols, an atomic with a buffer or region as its value can cover
multiple elements even if the destination looks like `C[i]`. The frontend
checks both operands and rejects tile-region atomics. A write through a local
alias of an output element also prevents a complete coverage claim.
If an older capture used an atomic with a variable or buffer as its value,
or wrote through a local alias, its saved observation plan may no longer
match discovery. Regenerate the capture and diagnosis with the current CLI
before replaying. The verifier does not upgrade incomplete evidence.

## Discovery and runtime meaning

The following details apply to the full `writebacks` capture path.

Source analysis traverses the selected function, including loops and branches.
Probes run immediately before supported writes on the original execution path.
They record logical origin/extent, bounds, active conditions, CTA, frontend
thread, loop coordinates/ordinals and visit. Original writes and atomics are not
replayed. Request operand collection adds no destination read or cooperative
staging synchronization. A separate uniform early `finish` may add a CTA
completion barrier, according to the [completion policy](design.md#completion-policy).

Every expected frontend thread emits end counts across the selected CTA domain.
The budget reserves these end records first and then whole requests. Truncation
keeps a valid partial prefix without claiming unique attribution. For large
grids, end-record requirements alone can exceed the budget and reject capture.

Matching tests whether an active request covers an anomalous logical coordinate.
`unique_cta` means all ordinary covering requests in complete evidence belong to
one CTA, potentially across multiple writes. `multiple_ctas` and
`atomic_contributors` preserve alternatives. Incomplete discovery, logging or
binding yields `incomplete`. Complete evidence with no covering request yields
`no_observed_writer`, not a root-cause conclusion.

The target must bind to the selected frontend parameter with compatible snapshot
shape/stride and zero Buffer offset relative to the parameter pointer. A runtime
tensor storage offset is already included in that pointer. Aliased parameters
or unproven internal nonoverlap reduce coverage; ordinary transpose/padding
views can pass nonoverlap checks.

Unknown calls, closures, alias escape/rebinding and unsupported expressions are
discovery gaps, not evidence of no writes. Known writes may still be captured,
but cannot establish unique attribution. No supported write is an early error;
compile-time unbuilt points reduce coverage unless the exclusion conditions
below are satisfied. Request records establish
arrival, not physical completion or last-writer ordering.

## Compile-time branch evidence

For relevant `if/else` statements, frontend callbacks record the arms visited
during IR construction without re-evaluating predicates or generating GPU code.
The observations are isolated per build and retained as `frontend_branch_arms`
in the unbound point's binding metadata in hashed `writeback-bindings.json`.
Derived writeback summaries expose `excluded_branch` when an ancestor branch
was constructed exclusively through the opposite arm.

The matcher waives that point's missing binding only if its capture is complete
and empty and another bound point for the same target in the same launch and
compilation has an exact binding to the selected parameter. This does not waive
discovery gaps, alias checks, truncation or unexpected records. Runtime branches
whose two arms were constructed remain ordinary bound points. No-`else` branches
without opposite-arm evidence and old captures without arm metadata retain
conservative coverage; absence of records alone never proves exclusion.

## Saved evidence

`writebacks.json` stores targets, binding and coverage;
`writeback-events.jsonl` stores requests. Both are reconstructed and verified
from TLDBG3 and compile-point metadata; arbitrary files cannot enable attribution.
`location.json` adds coverage and `errors.jsonl` retains every candidate.
HTML previews the first 100 anomalous elements.

The [main report](output-location.md#main-report-integration) validates and
displays saved results. Opening it does not repeat comparison or CTA matching.
