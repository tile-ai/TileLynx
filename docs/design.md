# How TileLynx works

## Runtime capture

A [monitor](usage.md#capture-from-user-source) selects source statements, buffers,
CTAs and loop iterations. [Source analysis](../src/tilelynx/source_analysis/)
resolves each statement and its enclosing loops, branches and thread groups.
[Instrumentation](../src/tilelynx/instrumentation/) rewrites a temporary copy.
The driver runs the original and instrumented kernels separately.

For a scalar, a participating thread can emit its own value directly. For a
fragment, participating threads copy their elements to shared memory, synchronize
and let the reader inspect the selected region. A second synchronization protects
the staging area from reuse. The user must select a point where the data is ready
and all participating threads can reach the collective.

### Completion policy

When the observed statement is a direct child of the kernel body and the
body contains no `return`, TileLynx closes the point immediately after
collecting its data. Selected threads emit their end records. All threads
in the CTA then reach `T.sync_threads()` outside the selection predicate,
so printing finishes before later changes to the warp register budget.
Nested points and kernels with returns use exit-aware completion without
this extra barrier. Collective staging has its own synchronization requirements.

Completion records let the [parser](../src/tilelynx/protocols/) distinguish
an unvisited point from a truncated capture or lost packets. Records are grouped
by launch, point, CTA, thread and visit. See the [record budget](usage.md#record-budget)
when choosing a region. The [detail level](usage.md#choosing-value-detail)
controls what the report displays.

## Compiler information

[Compiler observers](../src/tilelynx/compiler_analysis/) read layout mappings
after LayoutInference. With `--ir-provenance`, TileLynx follows source operations
across layout inference, tile expansion and the final device IR. A source location
can match more than one statement. The [IR guide](ir-provenance.md) describes
how to distinguish direct source matches from related storage accesses.

## Offline analysis

`analyze` checks captured observations against a Python reference.
`locate` scans a saved output for nonfinite values or mismatches.
[Writeback attribution](writeback-attribution.md) matches anomalous coordinates
to observed writes. Overlapping writers remain candidates. Targeted replay
collects new evidence from another execution.

The [report builder](../src/tilelynx/reporting/) combines the saved source,
compiler data and runtime checks into JSON and a self-contained HTML report.
Opening the report requires no GPU or driver execution.
