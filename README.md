# TileLynx extended validation

This branch contains test drivers, reference data and pinned TileOPs workloads.
Use the wheel built from the source branch. Record both revisions and the
wheel checksum when sharing results. This branch has no runtime package.

```bash
python -m pip install --no-deps --force-reinstall ../TileLynx/artifacts/package/dist/tilelynx-*.whl
python tests/run_cpu.py --output artifacts/cpu
```

Use an environment with compatible PyTorch and TileLang. See the
[test guide](tests/README.md), [fixed workloads](tests/tileops/README.md)
and [scope of the TileOPs checks](docs/tileops-repository-validation.md).
Generated captures and result JSON stay outside Git.

## Release evidence

Build the candidate with `tests/validate_package.py` in the source checkout.
To reproduce a published run, check out the source and validation revisions
listed in its `tileops-results.json` and use the wheel with the recorded SHA-256.
Keep its `summary.json` beside `dist/`. Keep the source checkout at the build
commit. If the distributions are stored elsewhere, pass `--source-root /path/to/TileLynx`
to both commands below. Use that wheel and the same clean
validation checkout for every [Docker run](https://github.com/tile-ai/TileLynx/blob/main/docker/README.md).
From this checkout, pass each Docker output root once. Use a single
`--batch` for one full run or repeat the flag for disjoint sets of case IDs.

```bash
dist=../TileLynx/artifacts/package/dist
python tests/tileops/release.py --dist "$dist" --batch ../TileLynx/artifacts/tileops --output artifacts/evidence
python tests/tileops/release.py --dist "$dist" --record artifacts/evidence/record.json --output artifacts/release
```

The collector checks the wheel and validation scripts against the run identities,
checks every generated plan and requires a passing result for every fixed case.
The schema 3 record binds both commits, the build hashes and observed plan hashes.
Staging checks both Git revisions, the build summary and the complete source ZIP.
Every case must appear in exactly one named batch and its result must identify
that batch. The command then writes release files and checksums.
Older results without observation hashes cannot certify a new release.
