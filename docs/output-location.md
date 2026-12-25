# Output tensor anomaly location

`locate` checks the post-launch logical snapshot of a selected global
argument or result. With verified writeback records it also attaches candidate
CTAs. It never guesses CTAs from tensor shape or equates a write with the numeric
root cause.

## Interface

```bash
tilelynx locate capture --launch 0 --list-targets
tilelynx locate capture --launch 0 --target output:0 --output check
tilelynx locate capture --launch 0 --target parameter:2 \
  --reference expected.json --atol 1e-5 --rtol 1e-4 --output comparison
```

Indices start at zero. `output:N` follows compiled `out_idx` return order;
`parameter:N` follows frontend kernel parameter order, not positional Python
call order. The target list includes names, shapes, dtypes and selectors. The
user selects the diagnostic target; the tool does not infer algorithm outputs.

```json
{"shape": [2, 2], "dtype": "float32", "values": [1, 2, 3, 4]}
```

Reference values are flat row-major. Special values use strings `NaN`, `+Inf`,
`-Inf`. Floating references may use higher precision without requantization to
the target dtype. Integer literals in a floating reference keep their exact
value during comparison, including above the binary64 safe integer range.
Use an integer literal when unit differences matter at that scale.
Integer/bool references require the same dtype and zero
tolerance, preserving 64-bit values. Shape must match exactly; there is no
broadcasting. Scalars, empty tensors and higher dimensions are supported.

Default tolerances are zero. Comparison uses
`abs(actual-expected) <= atol + rtol*abs(expected)`. NaN never matches; equal-sign
infinities match. Without reference, only NaN/Inf are reported; finite values
are not thereby correct. Empty tensors have a separate `empty` outcome.

New captures use the instrumented after-snapshot. Older captures with mandatory
bitwise agreement use the baseline. Snapshots already follow logical order,
including for strided views. Print coverage and comparison coverage are independent.

## Sample-first comparisons

For schema 3 captures, both `locate` and `analyze` accept `--compare-mode`.

```bash
tilelynx locate capture --launch 0 --target output:0 \
  --reference expected.json --compare-mode fail-fast --output first-error
tilelynx analyze capture --reference reference.py \
  --compare-mode sample --output quick-check
```

| Mode | Behavior |
| --- | --- |
| `full` (default) | Preserve existing checks. `locate` records every anomaly. `analyze` checks agreement and may stop at a mismatch. |
| `fail-fast` | Probe up to 256 elements, expand to 4,096 in total, then check remaining positions. Stop at the first difference in probe order. |
| `sample` | Use the same probes and stop at the first difference or the sample limit. |

Probes include corners, a center position and deterministic samples spread across
the logical tensor. They use the same tolerances as a full comparison. The first
difference can have a higher index than another error. Use `full` to enumerate
all anomalous coordinates and their candidate CTAs with `locate`.

`locate` reports `checked_elements`, `elements` and `scan_complete`. Counts and
maxima describe checked elements only. A clean subset has outcome `sample_clean`.
`analyze` probes each post-call tensor, checking all tensors in a launch before
expanding the sample. It stops tensor comparison at the first difference per
launch, retaining all launches and observation-point checks. See each launch's
`tensor_check` for totals and the first difference. `argument:N` and `output:N`
refer to the provider's zero-based argument and return lists.

A clean subset returns exit code 3 (`matched: null` for `analyze`). A confirmed
difference returns 2. When the probes exhaust a tensor, its result is complete.
Evidence verification, JSON parsing and Python reference execution still run
in full. These modes affect offline comparison only.

## Large tensor comparisons

Full scans and the remaining positions after a clean precheck use blocks of up to
65,536 logical elements. `analyze` compares CPU tensors with PyTorch, retaining
the original strides. `locate` uses NumPy when available for scans of at least
32,768 elements, except FP8. Smaller scans, FP8 and installations without NumPy
use the standard-library decoder. No extra CLI options are required.

Floating comparisons use binary64 arithmetic. Finite operands whose difference
and tolerance both overflow receive a higher-precision check. Integer comparisons
preserve their original width. `locate` reads raw bits for each discrepancy and
retains logical coordinate order in full scans. In fail-fast mode, counts and
maxima stop at the first reported difference even if a block extends past it.
Temporary comparison arrays are bounded by block size. The saved snapshot,
parsed JSON reference and Python provider results still occupy memory.

## Artifacts

```text
check/
  location.json      # identities, target, outcome, counts and first 100 anomalies
  errors.jsonl       # recorded coordinates, values/bits, reference, errors and reasons
  report.html        # standalone preview and full-data download links
  reference.json     # optional original reference
  evidence.json      # input capture hashes
  manifest.json      # output hashes
```

Coordinates are zero-based logical tensor positions, not storage offsets or
GPU addresses. Without writeback capture, `locate` has no original CTA evidence.
For a recorded anomaly, [targeted replay](writeback-attribution.md#targeted-replay)
can collect separate CTA candidates with a bounded device log.
Verified writebacks add coverage and per-anomaly candidates. Output must be a
new, separate directory. Exit codes are 0 for a complete scan with no anomalies,
2 with anomalies, 3 for a clean subset and 1 for input or evidence errors.

## Main report integration

```bash
tilelynx report capture --location check \
  --location another-launch-check --output combined-report
```

Each diagnosis must originate from the same capture. Full artifacts are copied
to `evidence/locations/<n>/`. Tensor/launch selection is independent of observation
filters. Candidate writes navigate to the same launch/point and CTA, or existing
IR source associations. Missing provenance remains explicit.

Implementation: `output_analysis/targets.py`, `tensors.py`, `compare.py`, `run.py`
and `reporting/output.py`. It reuses evidence verification, numeric semantics and
bit decoding; it is separate from the Python observation reference interface.
