# Fixed TileOPs workload catalog

The [workload definitions](repository.json) pin
[TileOPs `6ddcb0f`](https://github.com/tile-ai/TileOPs/tree/6ddcb0fa4eca5d422ab175df0fa7a5208f788453)
and the seed used for input generation. Each row identifies the Op, workload,
dtype selection, registered sources and case ID.

Generate the full Markdown table from the validation checkout with Python.

```bash
python tests/tileops/catalog.py --output artifacts/catalog.md
```

Use the case ID with [the runner](../README.md#whole-manifest-fixed-op-catalog).
[Observation plans](repository-observations.json) specify the actual launches,
points and bindings. [Explicit entries](kernel-entries.json) select particular
programs within an Op.
