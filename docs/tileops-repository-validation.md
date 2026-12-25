# What the TileOPs checks establish

The unit of coverage is one fixed workload per manifest Op at the
[pinned revision](../tests/tileops/cases/repository.md). A passing workload
covers its recorded launches, selected observations and output contract.
Other shapes, dtypes and kernel specializations require their own tests.
Access capture and CTA writeback attribution have [separate checks](../tests/README.md).

## What runs

1. The runner checks the upstream revision, manifest membership, registered
   paths and source hashes against the [catalog](../tests/tileops/cases/repository.json).
   It prepares the declared inputs, including saved forward states when needed.
2. For reviewed cases, the runner selects an existing plan by ID. For other
   workloads, it discovers the launched programs and constructs a plan using
   source analysis or [explicit entries](../tests/tileops/cases/kernel-entries.json).
3. The runner checks each plan against the [frozen suite](../tests/tileops/cases/repository-observations.json).
   Cases match by ID. Launch and observation arrays retain their order.
   Changes to a line, expression, CTA, thread or binding fail the case.
4. The worker validates source anchors and actual launches, then captures each
   selected source independently. It checks the records against the declared
   sample bindings and compares both executions with a numerical reference.

## How to interpret a pass

The fixed workloads use single-element observations in CTA 0. A snapshot-bound
sample must match its own execution bit for bit. An intermediate with an
independent numerical reference uses its declared tolerance. Missing records,
invalid bindings and failed or incomplete output checks prevent acceptance.

Baseline and instrumented snapshots are also compared across executions.
A workload can pass with variation when the independent checks pass. The
comparison cannot establish why two executions differ. Use the
[repeatability diagnostic](../tests/tileops/README.md#uninstrumented-repeatability-diagnostic)
to examine a saved fixture without device instrumentation.

## Output references

The suite uses the declared TileOPs comparator or an explicit CPU reference.
A negative control tests whether a comparator rejects a deliberately changed
result. A workload without a negative control still compares the actual outputs
with its reference.

- **GLAChunkFwd** checks the output and final state, then compares saved FP32
  chunk states with the third Torch reference output. The state tolerances are
  `atol=1e-4` and `rtol=1e-2`.
- **DeltaNetChunkFwd** uses the complete upstream reference when available.
  When the upstream check covers only `o`, the [CPU supplement](../tests/tileops/scenarios/deltanet.py)
  checks `S, Aw, Au, w, u` using float64 triangular solves and chunk recurrence.
  A failed upstream check still fails the case.

## Reproduce a release

Use the [runner guide](../tests/tileops/README.md) and the validation revision
recorded with the wheel. The [evidence collector](../README.md#release-evidence)
checks disjoint batches, actual plan hashes, test scripts, installed runtime
files and output results before producing the release record. Consult the
record packaged with a specific release for its results.
