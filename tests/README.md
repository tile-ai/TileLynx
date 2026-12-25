# Extended tests

Install the candidate wheel as described in the [setup guide](../README.md).

## Choose a scope

| Scope | Entry point | Checks |
| --- | --- | --- |
| Small GPU smoke test | [README first capture](https://github.com/tile-ai/TileLynx/blob/main/README.md#first-capture) | GEMM reference, runtime collection, layouts, IR and HTML |
| Multiple outputs | [validate_multiple_outputs.py](validate_multiple_outputs.py) | CUDA driver checks values and indices, with a mismatch in either output or both outputs correct |
| NaN, Inf and cast precision | [validate_nonfinite.py](validate_nonfinite.py) | Eight observations, three explicit casts, two output scans and one HTML report |
| Large-grid CTA replay | [validate_attribution.py](validate_attribution.py) | Two launches, 65,536 CTAs, one NaN, input drift, damaged evidence and integrated HTML |
| CPU/frontend regression | `run_cpu.py` | Automatically discovered `test_*.py` files, each in its own process |
| Whole-manifest acceptance | `tileops/repository.py --accept` | One fixed workload per Op, all selected kernel observations and output references |
| Dedicated GPU/browser checks | `validate_*.py`, `reporting/browser_*.py` | Targeted synchronization, provenance, writeback and report interactions |

These scopes are separate. A successful package check does not run GPU kernels;
a successful numeric Op test does not validate every layout or IR association.

## Nonfinite values and cast precision

Run this CUDA case from the repository root. It is also part of
[`validate_compatibility.py`](validate_compatibility.py).

```bash
python tests/validate_nonfinite.py --output artifacts/nonfinite
```

The [kernel](../examples/unified/nonfinite.py) uses one CTA and 32 threads.
The [monitor](../examples/unified/nonfinite.json) records each thread before
and after four statements. The driver checks both outputs against PyTorch,
allowing matching NaNs. The validator independently checks all 256 observed
values by thread, the point summaries, three cast diagnostics and both full
output scans. Both `locate` calls must return 2 because the inputs deliberately
include nonfinite values. The validator returns 0 when all checks pass.

Open `artifacts/nonfinite/report/report.html`. Expand **NaN/Inf by observation
point (source order)** and **Casts and sensitive operations**. In the point
details, inspect thread 7 across the following statements.

| Point pair | Thread 7 | Evidence across all threads |
| --- | --- | --- |
| `fp16_in` → `fp16_out` | 100000 → +Inf | Three finite values become infinite. One finite nonzero value becomes zero. |
| `bf16_in` → `bf16_out` | 100000 → 99840 | The BF16 branch reads the original FP32 input. Its maximum absolute change is 160. |
| `widen_in` → `widen_out` | +Inf → +Inf | Widening to FP32 retains the infinities. |
| `multiply_in` → `multiply_out` | +Inf → NaN | The driver sets the multiplier for thread 7 to zero. |

Threads 4, 5 and 6 already carry NaN, +Inf and −Inf at entry. The final
product has six nonfinite elements and the BF16 output has three. The known
kernel data flow allows this comparison. Source order alone cannot establish
propagation in an arbitrary kernel.

## Targeted CTA replay

Run `python tests/validate_attribution.py --output artifacts/replay-check` on a
CUDA host. For comparison with the original writeback protocol, generate its
fixtures first and pass their directory to the replay check.

```bash
python tests/validate_writebacks.py --output artifacts/writebacks
python tests/validate_attribution.py --output artifacts/replay-all --small artifacts/writebacks
```

The additional checks cover overlap, atomics, loops, dynamic grids, zero hits,
overflow and rejection of ambiguous or unsupported writes. See the
[replay contract](https://github.com/tile-ai/TileLynx/blob/main/docs/writeback-attribution.md#targeted-replay).

## CPU/frontend regression

Use an environment with compatible PyTorch and TileLang. This hides the GPU but
still uses TileLang's frontend and TIR dependencies:

```bash
python tests/run_cpu.py --output artifacts/cpu-check
```

The runner discovers all root and reporting `test_*.py` suites, records a log per suite and writes `summary.json`. It continues after
failures and returns nonzero for a failure, timeout, empty suite or skipped test.
`--timeout` sets the per-suite limit (180 seconds by default). GPU and browser
integration scripts have separate entry points and are not silently counted here.

## All 213 fixed TileOPs cases

Follow the [TileOPs runner guide](tileops/README.md#whole-manifest-fixed-op-catalog)
to prepare the pinned checkout, run one workload or the complete suite, and
inspect failures. Use a fresh output directory on a filesystem with room for
inputs, tensor snapshots and reports. Start with one worker on large workloads.

See [validation scope](../docs/tileops-repository-validation.md) for the
numerical checks and [release evidence](../README.md#release-evidence)
for combining complete, disjoint batches.

## Targeted GPU and browser checks

Run GPU integration checks in the configured Linux/CUDA environment. Choose an
available GPU explicitly and use new output directories. For example:

```bash
CUDA_VISIBLE_DEVICES=0 python tests/validate_provenance.py \
  --output artifacts/provenance-check --compare-plain
CUDA_VISIBLE_DEVICES=0 python tests/validate_writebacks.py \
  --output artifacts/writeback-check
```

These exercise compiler provenance and output-writeback attribution respectively.
See [IR validation](https://github.com/tile-ai/TileLynx/blob/main/docs/ir-provenance.md) and
[writeback validation](https://github.com/tile-ai/TileLynx/blob/main/docs/writeback-attribution.md) for their scope.
Synchronization changes also need targeted sanitizer checks; see the
[thread-domain diagnostic](tileops/README.md#conv1d-thread-coverage).

The [CPU suite](#cpufrontend-regression) includes offline report tests. To check
browser interactions, install Playwright and provide a Chromium/Edge executable:

```bash
python -m pip install playwright
python tests/reporting/browser_provenance.py --reports artifacts/provenance-check \
  --browser /path/to/chromium --output artifacts/browser-check
```

This browser check consumes the six `*-report` directories produced by the
provenance validation above and checks source/IR navigation and narrow screens.
It replays saved reports without launching GPU kernels. Other
[browser scripts](reporting/) document their expected fixture directories in
source. See [report integration](https://github.com/tile-ai/TileLynx/blob/main/docs/output-location.md#main-report-integration) for the expected behavior.
