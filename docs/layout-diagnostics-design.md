# Layout capture and reporting

`run --layout` captures actual shared/fragment compiler layouts and associates
supported shared accesses. It reuses TileLang layout objects and plotting; it
does not add lowering instructions or a separate layout inference algorithm.

## Observation

On versions with official instrumentation, read-only subscribers observe the
same compilation session used by IR provenance. After LayoutInference, the
observer saves the returned IR, Buffer properties and layout map. It does not
replace the pass result. Older versions temporarily wrap the LayoutInference
factory and restore it in `finally`. Unsupported interfaces fail explicitly.

Baseline and instrumented layouts belong to separate compile instances.
Runtime requests are linked only to the same instrumented compilation.

## Layout contents

Fragments expose input/output shapes, thread mapping, thread-local indices and
replication. Thread-local indices are not final physical register numbers.
Shared layouts expose logical-to-storage expressions and declared strides and
offsets. Unremapped shared storage can be displayed as `declared_identity`;
this does not infer absolute addresses or final allocation size.

Small bounded layouts enumerate storage positions to show unused coordinates.
XOR expressions are recorded without assuming a hardware swizzle mode. Unknown
or dynamic expressions retain text and an unavailable reason.

Native plots are limited to 4,096 logical elements; fragment plots require 2D,
single-replica layouts. Missing Matplotlib or unsupported plots do not invalidate
kernel capture. JSON, IR and successful SVG plots are included in artifact hashes.

## Identity and access mapping

The frontend retains actual observed Buffers in worker memory. Access points
retain their target buffer, not temporary logging operands. Matching uses storage
Var identity and compatible shape/stride/offset, not names. Unique, ambiguous
and unmapped results remain distinct; baseline layouts are compile-level views.

Integer layout expressions are serialized into explicit JSON trees. Offline
evaluation uses defined integer arithmetic, comparisons, conditions and bit
operations with TIR widths; it imports no TileLang and uses no eval.

Requests map only when buffer identity and input shape agree. Masked requests
do not display active accesses; out-of-bounds elements are excluded. Each request
expands at most 256 elements, and each point at most 8,192, preserving omitted
and excluded counts. Shared 2D layouts of up to 1,024 elements also show a logical
grid with storage coordinates and blue request-region highlights.

These are logical request mappings, not completed memory transactions or bank
conflict diagnoses. Hardware constraints require operation-specific checks.

## Artifacts

```text
<baseline|instrumented>/compiles/<id>/
  artifacts.json
  layout/manifest.json
  layout/inferred-0.py
  layout/inferred-0.json
  layout/layout-0-0.svg
```

Reports embed SVGs and run offline.
