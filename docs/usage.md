# User guide

Start with the [README](../README.md) for installation. This guide describes
schema 3. See [system design](design.md) for architecture.

## Capture from user source

```bash
tilelynx run /path/to/driver.py \
  --source /path/to/package/kernel.py --monitor /path/to/monitor.json \
  --output artifacts/capture --sanitizer racecheck \
  -- --driver-option value
```

The original file is not changed. A temporary source copy is imported under the
original module name, preserving relative imports. Driver and source may be the
same file. `--source` is relative to the working directory; monitor `source` is
relative to the monitor directory. The explicit flag takes precedence. Output
directories must not exist. Arguments after `--` are passed to the driver.

### Monitor format

Use schema 3 for all observations. To migrate an older monitor, start with
a [working example](../examples/README.md). Each point needs a unique `id`.
The example observes `max_val` after line 66 in CTA `[0, 0, 0]`.

```json
{
  "schema": 3,
  "source": "/path/to/kernel.py",
  "budget": 65536,
  "points": [{
    "id": "running_max", "line": 66, "when": "after", "buffer": "max_val",
    "block": [0, 0, 0], "loops": []
  }]
}
```

`line` is the original statement's starting line; `when` is `before` or `after`.
`loops: []` selects all ancestor iterations. `{"line":59,"iteration":2}` selects
the second iteration of that loop, counting from one and restarting on each
entry. For Parallel, use original coordinates, such as
`{"line":45,"coordinates":[3]}`. A capture can contain up to eight points in
total, including each automatically discovered writeback site. The planner
rejects a larger plan before running the driver. Reports also list writeback
points whose kernels did not launch, with the status **Not launched**.

For a buffer `region`, the largest selected row-major element index must fit
in an unsigned 32-bit field (maximum 4,294,967,295). A larger buffer is allowed
when the selected positions fit. Static regions are checked during compilation.
Symbolic extents are checked again before the instrumented launch.

### Choosing value detail

For a ready 16 × 16 fragment named `acc`, keep the source line, block and
loop selection fixed. Choose how much detail to display.

| Goal | Configuration or report field |
| --- | --- |
| L1 · Read a summary | Set `"level": "summary"` on a value point. Inspect `points[].summary.samples` and `points[].coverage` in the report. |
| L2 · Inspect the lower-right 4 × 4 region | Set `"level": "selected"`, `"buffer": "acc"`, `"region": [[12,16,1],[12,16,1]]` and `"collective": {"ready": true}` at a uniform kernel-root point. |
| L3 · Inspect all 256 elements | Set `"level": "full"` on the whole buffer without `region`. Confirm a complete visit and inspect the coverage of the launch. |

Omitting `level` retains the usual detailed output. `selected` also accepts
an indexed element or a scalar. `full` requires a buffer. Access observations
do not accept `level`. See [the three-level GEMM monitor](../examples/unified/levels.json).

Summary mode omits element rows and their operation examples from the report.
Raw data remains available in the evidence directory, including snapshots.
L1 can summarize either L2 or L3 samples and has the same device cost as the
underlying observation. To collect fewer values on the device, narrow the
region or select fewer execution instances. This leaves launch snapshots unchanged.

### Collective values and thread selection

```json
{
  "id": "acc", "line": 82, "when": "after", "buffer": "accumulator",
  "block": [0, 0, 0], "loops": [],
  "region": [[0, 32, 1], [0, 64, 2]],
  "collective": {"ready": true, "uniform": true}
}
```

Each `region` dimension is `[start, stop, step]`; omission means the full tile.
Fragment/shared/global capture requires `ready`, declaring that the data is
ready. Inside loops or branches, `uniform` declares that all participating
threads reach the observation consistently. Explicit `T.ws`/`T.WarpSpecialize`
groups also require a reserved named `barrier` in 1..15. `fence_regs` is supported
for applicable WGMMA patterns; a fence does not replace asynchronous completion.

Whole-tile capture normally needs no thread selection: the debugger chooses a
reader. `collective.reader` is an advanced override, not the owner of the tile.
For scalar/local values, optional `thread` selects a frontend thread; omission
captures all arriving threads. Use a linear ID or `[x,y,z]`, with linear ID
`x + extent_x * (y + extent_y * z)`. Records state `thread_space: frontend`;
these IDs need not match physical threads after automatic warp specialization.

`buffer` may also be a pure indexed element, such as `tile[i,j]`. This introduces
a read; an out-of-bounds observation emits an error and skips that added read.
Selectors and exhausted budgets never bypass required collective barriers.

### Logical access observation

For a statement such as `v = T.if_then_else(i < n, x[i], 0)`:

```json
{
  "id": "input_access", "line": 42, "when": "before",
  "mode": "access", "buffer": "x", "operation": "read",
  "block": [0, 0, 0], "loops": []
}
```

The debugger records indices, path conditions, shape, logical stride and scope;
it does not read `x` again. Bind nested loads or side-effecting computations to
scalars before selecting them. Potentially undefined conditional divisions also
need explicit bindings, so instrumentation does not change evaluation conditions.

- `operation` may be `read`, `write`, `read_write` or `address`. Disambiguate
  multiple accesses with an indexed `buffer` or zero-based `occurrence`.
- Access points require `when: before`. Original loop/branch placement is retained.
  Conditional expressions, short-circuit logic and chained comparisons contribute
  path conditions.
- `T.copy` supports positional and `src`/`dst` keyword arguments. Select either
  buffer to record origin, extent and bounds. No `collective` or `region` is
  required. Operand collection itself adds no barrier; eligible uniform
  kernel-root observations can add a CTA completion barrier in `finish`,
  outside selection predicates, as described in the [completion policy](design.md#completion-policy).
- Scalar `T.Cast(dtype, value)` and lowercase `T.cast(value, dtype)` can wrap
  an observed buffer read, including supported nested and masked forms.
  For `v = T.Cast("float32", x[i])`, access observation records `x[i]` with
  the source buffer's dtype and byte offset. It preserves the original cast
  and does not sample its converted value; use a value observation for that.
  Index, condition and side-effect checks still apply.
- Single-element `T.atomic_add/min/max` targets are `read_write`; `T.address_of`
  is `address`. The original primitive is not replayed. Taking an address is not
  proof of a memory read or write.
- Unknown buffer macros, whole-tile atomics, nested loads and unsupported
  assignment forms require adapters. Side effects that could change index
  evaluation are rejected rather than sampled at a different time.

`accesses.jsonl`, `access-summary.json` and `access-report.md` retain source,
launch, point, thread, loop identity and `origin/extent/shape/stride/active`.
Statuses distinguish in-bounds, partial overlap, out-of-bounds, masked and empty
requests. Tail-copy overlap is not by itself proof of an illegal hardware access.
Derived byte offsets use the frontend logical buffer base and strides, not GPU
addresses or physical shared layouts. Examples:
[access.py](https://github.com/tile-ai/TileLynx/blob/validation/examples/unified/access.py),
[access_expressions.py](https://github.com/tile-ai/TileLynx/blob/validation/examples/unified/access_expressions.py).

## Completeness and artifacts

Keep saved snapshots read-only. Identical tensor data may share a hard link
inside one capture or one report. Editing one linked file changes the others.
Reports have their own copies and can be moved independently. Copy tools that
expand links may require more disk space. Review source files, tensor data and
logs for sensitive information before sharing an artifact.

Records have independent run/compile/launch/point/frontend-thread/visit/element
identities. `visit` counts selected arrivals at that point and thread within a
launch. Loop coordinates and iteration ordinals are recorded separately.

TLDBG3 uses `D` data, `E` end counts and `X` invalid observation reads. Every
expected frontend thread in a selected block must emit an end record, including
zero-arrival and compile-time inactive points. The expected domain comes from
the frontend launch, not received logs. Inter-thread reordering is allowed;
missing end records or declared data are errors.

### Record budget

`budget` is at most 65,536 events per launch. End records are reserved first,
then complete visits. Budget exhaustion yields `partial`/`truncated`; missing
logs cannot be reclassified as normal truncation. Zero selected arrivals do not
prove that the original statement never executed.

For each point, calculate the guaranteed number of complete visits per emitter
using integer division. At least one visit must fit.

```text
available = budget // points // selected_CTAs - frontend_threads_per_CTA
visits    = available // (emitters_per_CTA * fields_per_visit)
```

A single reader or a selected thread counts as one emitter. Otherwise count
all frontend threads. A value visit uses one field per selected element. A
rank-r access or writeback uses 4r + 2 fields for the predicate, origin,
extent, shape, strides and offset. For one 2D writeback point, 128 reporting
threads and one visit, each CTA needs 128 + 128 × 10 = 1,408 records. The
default budget of 65,536 fits 46 CTAs. [Targeted replay](writeback-attribution.md#targeted-replay)
uses a separate bounded hit buffer.

### Capture directory

```text
capture/
  run.json / monitor.json / source.json / points.json
  records.jsonl
  baseline/                       # compilation/execution without monitor
  instrumented/                   # compilation/execution with monitor
    source/                       # original and rewritten source, driver
    compiles/<id>/                # IR, CUDA, configuration, point metadata
    launches/<id>/                # before/after arguments and return snapshots
    execution.json
    environment.json / process.json
    stdout.log / stderr.log
```

Both versions are compiled and run separately. Per-launch inputs, mutated
arguments and results are compared. Snapshots preserve dtype, storage aliases,
offset and stride; original arguments are not cloned in a way that breaks aliasing.
IR is exported as evidence, not used to admit numeric capture.

`run` exits with 0 for complete capture, 2 for complete capture with failed driver
numerics, 3 for truncation or unlaunched configured points, and 1 for execution,
evidence or synchronization errors. Failed artifacts are retained.

### Checking multiple outputs in the driver

Call `check_output` once for each output you want the driver to verify.
For example, a kernel that returns values and integer indices can use

```python
from tilelynx.numerics import check_output

check_output(values, expected_values, atol=1e-4, rtol=1e-3)
check_output(indices, expected_indices, atol=0, rtol=0)
```

For integer and Boolean outputs, use a reference of the same dtype and set both
tolerances to zero. This includes INT8, UINT8 and INT16. Floating outputs may
use higher-precision floating references. For FP8, the check preserves the
original bytes in mismatch details and widens the values for comparison.
The driver scans all elements in bounded blocks. Counts and error maxima cover
the entire tensor. Only the first 20 mismatches in logical row-major order
include coordinates and raw bits in the summary.

Torch can compare FNUZ tensors in the driver. The standalone `locate` decoder
supports `float8_e4m3fn` and `float8_e5m2` only for FP8. It rejects FNUZ
snapshots explicitly because their byte encodings differ.

During capture, each call returns its own summary. The baseline and instrumented
workers each save a separate `reference.json`. A single check keeps its original
summary format. From the second check onward, `checks` contains the individual
summaries and the top level reports totals. A later match cannot erase an
earlier failure. For a complete capture, a mismatch in either worker sets
`run.json`'s `numerical_status` to `failed` and `run` exits with code `2`.
The HTML overview shows this verdict under **Driver reference**, separately
from **Observation reference**, which reports the offline analysis.

Outside capture, a mismatch raises `AssertionError` immediately. See the
[two-output example](https://github.com/tile-ai/TileLynx/blob/validation/tests/fixtures/multiple_outputs.py) and the
[GPU regression](https://github.com/tile-ai/TileLynx/blob/validation/tests/validate_multiple_outputs.py).

## Reference analysis

```bash
tilelynx analyze artifacts/capture \
  --reference /path/to/reference.py --output artifacts/analysis
```

This runs on CPU with PyTorch, without importing TileLang or rerunning the kernel.
After validating capture evidence it calls the Python file's
`reference(inputs, points)` once per launch, using saved pre-call CPU inputs.
The provider returns `points`, `arguments_after` and `outputs`, covering the
numeric observations, call arguments and results. Access points are checked
separately and are not passed as numeric reference points.

An observation specification uses:

```python
{"schema": 3, "key": "execution", "dtype": "float32",
 "samples": [...], "atol": 1e-5, "rtol": 1e-5}
```

Each sample carries `thread/visit/coordinates/ordinals/index/value`. With
`key: logical`, omit thread/visit; the remaining coordinates must uniquely
identify expected values. Each failed observation counts once, even when
several threads share one unexpected logical key. Each expected key with no
observations adds one mismatch. Generate the expected key set independently, not by
shrinking it to received samples. Tensor expectations use
`{"tensor": expected_cpu_tensor, "atol": ..., "rtol": ...}`; scalar arguments
use Python scalars. Integers require equal dtype, zero tolerance and exact 64-bit
comparison. Floating values use `abs(actual-expected) <= atol + rtol*abs(expected)`.
NaN never matches; infinities match only with equal signs.

See [reference.py](https://github.com/tile-ai/TileLynx/blob/validation/examples/unified/reference.py) and
[advanced_reference.py](https://github.com/tile-ai/TileLynx/blob/validation/examples/unified/advanced_reference.py). The provider
is executable Python, not generated automatically or sandboxed. Outputs include
`analysis.json`, `report.md`, `elements.jsonl`, a provider copy and evidence.
The default `--compare-mode full` checks the requested outputs. With `fail-fast`,
a mismatch in the initial probes stops the comparison early. Clean probes lead
to a full check. With `sample`, a clean subset leaves the result undecided.
These modes do not skip evidence verification or execution of the Python provider.

| `analyze` exit code | Meaning |
| --- | --- |
| `0` | All required checks matched |
| `1` | Evidence or interface error |
| `2` | Difference or incomplete capture |
| `3` | Sample matched, with elements still unchecked |

See [sample-first comparisons](output-location.md#sample-first-comparisons) for
the probe order, coverage fields and `locate` behavior.

For complete output tensors, use `locate` with a **JSON**, not Python, reference.
See [output location](output-location.md) and [writebacks](writeback-attribution.md).
For large grids, use [`attribute`](writeback-attribution.md#targeted-replay)
to replay one anomalous coordinate and attach it with `report --attribution`.

## Offline reports

```bash
tilelynx report artifacts/capture \
  --analysis artifacts/analysis --output artifacts/report
```

Open `report.html` directly. Generation and browsing need no GPU, TileLang,
PyTorch, server or network. Omitting `--analysis` still shows raw observations,
nonfinite values, accesses and compiler artifacts; comparison is marked not
provided. The report supports schema 3 captures.

Select an observation and use Values, Accesses, Layouts, IR/CUDA and Context tabs.
Filter by launch, block, frontend thread, nested loop identity and visit. Missing
matrix elements remain missing. Raw bits, expected values and errors remain in
the details. Baseline and instrumented compiler artifacts are separate.

```text
report/
  report.html / report.json / manifest.json
  evidence/capture/
  evidence/analysis/               # optional
  evidence/locations/<n>/          # optional full locate results
  evidence/attributions/<n>/       # optional targeted replay evidence
```

Repeat `--location <directory>` for multiple tensors/launches from the same
capture. The report validates saved diagnoses and their origin; it does not
rerun comparison or attribution. Result counts and coverage remain visible;
details are collapsible and anomalies are red. Candidate writes navigate to
source/access evidence or IR when `--ir-provenance` was enabled at capture time.

When reviewing a sampled result, compare the number of checked elements with
the total. A clean sample can leave errors outside the checked set. Repeat the
offline check with `--compare-mode full` to cover all elements, then generate
a new report from the same capture.

Sharing the whole directory preserves evidence downloads. Standalone HTML
retains its embedded view. Output must be a new directory separate from inputs.
Successful generation is distinct from complete capture or matching numerics.

Expand **NaN/Inf by observation point (source order)** to find affected points.
Compare matching CTA, thread, loop and element records at the input and output
of an operation. Use `locate` to check the final tensor. Source order alone
cannot establish where an anomaly originated or how it propagated.

The [nonfinite example](../examples/unified/nonfinite.py)
shows how to follow one thread from FP16 overflow through FP32 widening to a
NaN in the final product, and compare it with a separate BF16 branch.

### Casts and sensitive operations

For a direct scalar assignment such as `y = T.Cast("float16", x)` or
`y = T.cast(x, "float16")`, observe `x` before and `y` after the same line.
The report pairs samples from the same execution, including the same thread
and visit. Without an unambiguous pair the conversion is marked *Not collected*.

The maximum absolute change covers pairs with two finite values. Separate
columns count finite values that became positive or negative infinity and
finite nonzero values that became zero. Expand the operation to see the first
pair of each kind, even when it falls outside the first 20 examples.
A change may reflect intentional rounding. These observations leave the
numerical verdict unchanged.

For `D[tx] = T.cast(A[tx], "float16")`, use `A[tx]` before and `D[tx]` after.
Keep the selectors identical. Implicit conversions during `T.copy` and casts
inside expressions such as `T.cast(x, "float16") * scale` have no separate cast
diagnostic. Observe both ends to compare distributions. For a nested cast,
bind its result to a temporary if you need to isolate the conversion from the
following arithmetic.

Division, sqrt and rsqrt checks require explicit operand observations. Missing
operands remain *Not collected*. `--near-zero 1e-8` sets the divisor threshold.

## Current limits

- Automatic `Pipelined(num_stages=...)` is supported; handwritten order/stage/
  sync/group schedule arrays need adapters and are rejected.
- While/break/continue retain their source semantics. Frontend Python returns
  are not GPU early returns; only a trailing bare kernel return is accepted.
  Loop-else and unknown scopes are diagnosed explicitly.
- Ready/uniform/group-barrier declarations are user contracts. They do not prove
  asynchronous completion, arbitrary branch uniformity or cross-CTA snapshots.
- Symbolic input shape/stride, noncontiguous and zero-stride views, named keyword
  arguments and the caller's current stream are supported within validated
  expression rules. Positional arguments follow ABI order. Use positional
  arguments when display names repeat and a keyword would be ambiguous.
  Launches are synchronized for capture. CUDA Graph and
  concurrent cross-stream timing analysis are not supported.
- Zero-dimensional snapshots are supported, but the validated TileLang baseline
  cannot compile zero-dimensional tensor parameters.
- Integer expression adapters preserve division, remainder, casts and widths;
  they do not solve arbitrary symbolic equations. Division by zero and signed
  overflow are explicit errors. Baseline execution must succeed; failed-kernel
  partial-log recovery is not implemented.
- Printing, staging and barriers affect performance. Direct scalar capture supports
  `float8_e4m3fn` and `float8_e5m2`. Check collective staging and casts separately for each kernel.
