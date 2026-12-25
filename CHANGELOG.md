# Changelog

## 0.3.0

- The [monitor guide](docs/usage.md#monitor-format) now places the schema 3
  example next to the field definitions and explains how to select detail levels.
- Inspect the same GEMM capture through runtime values, layout plots and
  source-linked IR with the [Docker smoke test](docker/README.md).
- Build release packages from a clean commit and verify file names and contents
  in the wheel, source distribution and source ZIP.
- Run the [extended validation suite](https://github.com/tile-ai/TileLynx/tree/validation)
  separately from the package. Fixed TileOPs runs check observation plans
  before accepting capture and reference results.
