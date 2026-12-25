# Local checks

Run these commands from the checkout root. Use fresh output directories.

```bash
python -m pip install build ruff==0.14.13
ruff check .
ruff format --check .
python tests/test_docs.py
python tests/validate_package.py --output artifacts/package
```

Commit changes before running the package check in a Git checkout. It rejects
dirty trees, builds from a clean export of HEAD and compares both source archives
with all tracked files. In an unpacked sdist without Git it checks the local files.

The package check builds the wheel from the sdist, verifies contents, checks the CLI
and runs offline tests in an isolated environment. Find the distributions and SHA-256
checksums under `artifacts/package/dist`. Pass `--upgrade-from path/to/previous.whl`
to check installation over an earlier version.

With PyTorch and TileLang installed, run the frontend and offline tests together.

```bash
python tests/run_cpu.py --output artifacts/cpu
```

The [GPU smoke test](../docker/README.md) runs on the installed wheel. For the
full CPU, GPU and TileOPs suites, use the [validation branch](https://github.com/tile-ai/TileLynx/tree/validation).
