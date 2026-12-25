# Examples

Run these commands from the repository root in a [configured environment](../README.md#installation).
Choose a fresh output directory for each capture.

| Example | What to inspect |
| --- | --- |
| [GEMM](../README.md#first-capture) | Inspect a 4 by 4 accumulator region, fragment and shared layouts, and source-linked IR. |
| [Detail levels](unified/levels.json) | Use this monitor with the GEMM driver to compare summary, selected and full views. |
| [Nonfinite values](unified/nonfinite.py) | Compare values before and after casts using the commands below. |
| [Targeted replay](../docs/writeback-attribution.md#targeted-replay) | Attribute one output anomaly to candidate CTAs on a large grid. |

```bash
tilelynx run examples/unified/nonfinite.py --monitor examples/unified/nonfinite.json --output artifacts/nonfinite
tilelynx report artifacts/nonfinite --output artifacts/nonfinite-report
```

The [validation examples](https://github.com/tile-ai/TileLynx/tree/validation/examples) include
more control-flow patterns, Python references and TileOPs drivers.
