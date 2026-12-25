# Layered tile IR provenance

## Usage

```bash
tilelynx run examples/unified/layout_gemm.py \
  --monitor examples/unified/layout_gemm.json --ir-provenance --layout \
  --output artifacts/ir-capture
tilelynx report artifacts/ir-capture --output artifacts/ir-report
```

In IR/CUDA, choose Layered tile provenance, a source operation, compilation
version and checkpoint. The full kernel is shown even for unmapped operations.
Numeric/access capture does not depend on this option.

## Native interfaces first

The presence of `PassInstrumentationTool`, `compile_pass_instrumentation` and
`get_stmt_span`, with spans enabled, selects `native_span`. Setting
`TILELANG_ENABLE_IR_SPAN=0` disables that native provenance path. Selection uses
interface capabilities, not a version string. See the official 0.1.14
[instrumentation](https://github.com/tile-ai/tilelang/blob/v0.1.14/tilelang/instrumentation/session.py)
and [Span API](https://github.com/tile-ai/tilelang/blob/v0.1.14/tilelang/ir.py).

Layout and IR consumers observe one isolated compilation session, retaining
official default tools and restoring any outer session on exit. Native observers
do not replace pass factories, add AttrStmt regions, rename buffers/variables or
overwrite native spans.

Stable source IDs and identity-returning `source_operation(call, id)` wrappers
record temporary-source anchors. These map AST-rewritten positions back to
original source operations without writing IDs into native IR. Spans must match
the exact file and one unique anchor range. Macro-definition locations, missing
spans and ambiguous matches remain unmapped; neighboring lines are not guessed.
Two original statements on one line can acquire separate rewritten line ranges.

## Checkpoints and legacy compatibility

| Checkpoint | Native path | Legacy path |
| --- | --- | --- |
| After LayoutInference | Evaluate/BufferStore spans and source anchors | Call source metadata |
| After LowerTileOp | Surviving spans on expanded statements | Temporary operation region, removed after capture |
| Final device IR | Surviving source statements | Private variable references or explicit storage read/write relationships |

Source IDs depend on the source digest and call range. They identify static
operations, not dynamic instances. Repeated writes remain separate operations;
debugger helper copies do not count toward original-source coverage.

Older versions retain `legacy.py`, existing Call Span/annotations, temporary
AttrStmt regions and variable/storage markers. No new intrinsic or installed
TileLang modification is introduced. Original annotations and graph reference
edges are preserved. User Layout/Fragment bindings use native object identity
rather than serialization that would recreate canonical variables. Lost final
identity remains unmapped.

## Reading evidence

- `linked`: at least one direct statement or operation region; not all instructions.
- `partial`: partial surviving native-span or legacy variable evidence.
- `related`: a storage/data relationship, retaining conditions and indices.
- `unmapped`: insufficient evidence; ordinary names and adjacency are not proof.

Shared storage can yield multiple source candidates. Print-read backtracking
retains branch/loop alternatives and bounded recursion. It is not general alias
or control-flow analysis and never attributes a before-statement value to a
later write. The explicit TMA adapter handles `tma_load(access_ptr(dst),
access_ptr(src), barrier, ...)`; descriptor-based transfers need other evidence.

Both compilation versions keep independent provenance. Legacy markers can affect
optimization, so validation compares outputs with provenance enabled/disabled;
it does not promise identical generated code. Native capture never silently adds
legacy markers to fill source-propagation gaps.

## Files and rendering

Each compilation saves a provenance manifest, `tile-N.py/json`,
`expanded-N.py/json` and `device.py/json`, covered by `artifacts.json` hashes.
The native backend also saves its source map, fragments and statement counts.
Those counts include nontarget statements and are not tile coverage percentages.

Full IR retains original line numbers. Blue highlights direct evidence; amber
marks final legacy relationships. Attached metadata is folded. Ambiguous or
unsupported text formats do not receive guessed highlights. CUDA text is
available separately without a CUDA-line attribution guarantee.
