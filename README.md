<br>
<br>

<p align="center">
  <img src="docs/assets/brand/tilelynx-mark-v1.png" alt="TileLynx lynx logo" width="129" align="middle">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand/tilelynx-wordmark-dark.svg">
    <img src="docs/assets/brand/tilelynx-wordmark-light.svg" alt="TileLynx" width="345" align="middle">
  </picture>
</p>

<p align="center">
  <img src="docs/assets/brand/divider.svg" alt="" width="506">
</p>

<p align="center">
  <a href="https://github.com/tile-ai/TileLynx/blob/validation/tests/tileops/README.md"><img src="docs/assets/brand/tileops-coverage.svg" alt="TileOPs test suite with 213 fixed workloads"></a>
  <a href="#tested-versions-and-scope"><img src="docs/assets/brand/tilelang.svg" alt="TileLang: tested on 0.1.16"></a>
  <a href="#installation"><img src="docs/assets/brand/python.svg" alt="Python: minimum version 3.10"></a>
  <a href="LICENSE"><img src="docs/assets/brand/license-mit.svg" alt="License: MIT"></a>
</p>

**Debug a TileLang kernel from a line of source code.**

TileLynx integrates and extends [TileLang](https://github.com/tile-ai/tilelang)'s
debugging tools for custom kernels and [TileOPs](https://github.com/tile-ai/TileOPs)
operators. Select a tile operation and inspect its runtime values, memory layout
and lowered IR in one offline HTML report. If an output differs from a reference,
trace the affected elements back to candidate writes and thread blocks (CTAs).

[Quick start](#first-capture) · [User guide](docs/usage.md) ·
[Examples](examples/README.md) · [Validation](#testing-and-validation) ·
[Contributing](CONTRIBUTING.md)

## Capabilities

| Capability | What you can inspect |
| --- | --- |
| [Runtime capture](docs/usage.md#capture-from-user-source) | Tensor values and logical accesses at selected source locations, CTAs and loop iterations |
| [Numerical analysis](docs/output-location.md) | Reference mismatches, nonfinite values and candidate writeback CTAs |
| [Layout analysis](docs/layout-diagnostics-design.md) | Shared and fragment mappings, including native TileLang plots |
| [Source-linked IR](docs/ir-provenance.md) | Full kernel IR at three compiler checkpoints, with related source operations highlighted |

### From an output mismatch to a candidate CTA

CTA `[2, 1, 0]` wrote a region containing the mismatched element `[8, 6]`.
This identifies a possible writer. The error may have originated earlier.

![Output comparison and candidate writeback CTAs](docs/assets/design/cta.png)

*This H200 copy example uses TileLang 0.1.12. We changed one reference value
from 62 to 63 to demonstrate [CTA attribution](docs/writeback-attribution.md).*

<details>
<summary><strong>Explore runtime values, layouts and source-linked IR</strong></summary>

#### Runtime values

Filter the 4 × 4 GEMM accumulator region by CTA, thread, loop and visit.
This driver checks the final output and leaves the intermediate values unscored.

<img src="docs/assets/design/numeric.png" alt="GEMM runtime values and observation filters" width="720">

#### Shared and fragment layouts

Inspect mapping expressions and native TileLang plots. Fragment labels identify
threads and thread-local positions; shared mappings describe storage coordinates.

<img src="docs/assets/design/layout.png" alt="Compiler-inferred fragment mapping and native layout plot" width="720">

#### Source-linked IR

Select an operation and an IR checkpoint. The viewer retains the full kernel and
highlights statements with source evidence; missing associations stay unmapped.

<img src="docs/assets/design/ir.png" alt="Full lowered kernel IR with source-associated lines highlighted" width="720">

These three panels come from the same H200 GEMM capture with TileLang 0.1.14.
The IR panel shows the input copy at line 17 after `LowerTileOp`.

</details>

## Installation

Use Python 3.10 or newer. For GPU capture, prepare PyTorch, TileLang and a
compatible CUDA toolchain. We test on Linux with NVIDIA H200. Install from
the checkout root and add Matplotlib for native layout plots.

```bash
python -m pip install -e .
python -m pip install matplotlib
tilelynx --version
```

For a [release wheel](https://github.com/tile-ai/TileLynx/releases), use
`python -m pip install --upgrade <wheel-path>`. Run `tilelynx` or
`python -m tilelynx` on the command line and `import tilelynx` in Python.

`report` and `locate` work offline with the standard library. NumPy accelerates
large scans. `analyze` runs your Python reference with CPU PyTorch.

## First capture

```bash
tilelynx run examples/unified/layout_gemm.py \
  --monitor examples/unified/layout_gemm.json \
  --layout --ir-provenance --output artifacts/gemm-capture
tilelynx report artifacts/gemm-capture --output artifacts/gemm-report
```

Open **`artifacts/gemm-report/report.html`** to inspect the accumulator and
final output check. Use new directories for each run. Keep snapshots read-only
because identical data may share hard links.

### Choose what to capture

The [example monitor](examples/unified/layout_gemm.json) uses
[schema 3](docs/usage.md#monitor-format), the supported configuration format.

```json
{
  "schema": 3,
  "source": "layout_gemm.py",
  "points": [{
    "id": "gemm",
    "line": 25,
    "when": "after",
    "buffer": "accum",
    "block": [0, 0, 0],
    "loops": [],
    "region": [[0, 4, 1], [0, 4, 1]],
    "collective": {"ready": true}
  }]
}
```

- `region` uses `[start, stop, step]` per dimension: here,
  `accum[0:4:1, 0:4:1]`, or 16 elements.
- `block` selects a CTA; `loops: []` leaves ancestor iterations unfiltered.
- `ready` declares that the collective tile is ready to read. Inside loops or
  branches, collective capture also requires uniform participation.
- `source` is relative to the monitor file. `line` refers to the original source;
  update it when moving the observed statement.

If the kernel lives outside the driver, pass `--source /path/to/kernel.py`.
Arguments after `--` go to the driver. See [source selection](docs/usage.md#capture-from-user-source).

## Choose a workflow

| Task | Command | Guide |
| --- | --- | --- |
| Capture values and logical accesses | `run` | [Source observations](docs/usage.md#capture-from-user-source) |
| Compare observations with a Python reference | `analyze` | [Reference analysis](docs/usage.md#reference-analysis) |
| Find anomalies in a complete output tensor | `locate` | [Output diagnosis](docs/output-location.md) |
| Replay one anomalous coordinate on a large grid | `attribute` | [Targeted writeback replay](docs/writeback-attribution.md#targeted-replay) |
| Explore saved results in HTML | `report` | [Reports and navigation](docs/usage.md#offline-reports) |

Both `locate` and `analyze` default to `full`. For a quicker failure on large
tensors, use [`--compare-mode fail-fast`](docs/output-location.md#sample-first-comparisons).
It checks a sample first and continues through the tensor if the sample matches.
Use `sample` for a bounded check. A clean subset returns exit code `3` (inconclusive).

Without a reference, `locate` detects NaN and Inf. Enable
[writeback capture](docs/writeback-attribution.md#configuration) to identify
candidate CTAs in the original execution.

## Testing and validation

The [package check](tests/README.md) builds a wheel from the source distribution
and tests it in a clean environment. Run the [Docker smoke test](docker/README.md)
to check GEMM, layouts, source-linked IR and offline HTML on a GPU.

## Tested versions and scope

Frontend checks use [TileLang 0.1.16](docs/ir-provenance.md#checkpoints-and-legacy-compatibility).
The TileOPs badge counts [fixed workloads](https://github.com/tile-ai/TileLynx/tree/validation)
with single-element observations in CTA 0 and output reference checks.
Separate tests cover access capture and CTA attribution.

### Usage notes

- Start with an explicit `@T.prim_func` and `tilelang.compile`. Direct eager
  execution without a source PrimFunc is outside this capture path.
- Choose [summary, selected elements or full tile](docs/usage.md#choosing-value-detail)
  per value point. Summary mode keeps raw capture evidence for offline checks.
- Full-grid writeback logging reserves one end marker per frontend thread.
  At 128 threads per CTA, 512 CTAs exhaust the 65,536-record budget on markers
  alone. One 2D writeback point with all threads reporting fits 46 CTAs for
  one visit. See [the budget formula](docs/usage.md#record-budget).
  For larger grids, [replay a single anomaly](docs/writeback-attribution.md#targeted-replay)
  with a trusted, repeatable driver. Replay candidates apply to that execution.
- A failed kernel may leave logs and snapshots. Complete reports require a
  successful execution of both baseline and instrumented kernels.

Captures support up to eight observation points, including discovered writes.
Printing can affect timing and resource use. Check [capture limits](docs/usage.md#current-limits)
and [IR association coverage](docs/ir-provenance.md#reading-evidence) for your kernel.

TileLynx uses the [MIT License](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md).
