# GPU validation with Docker

Run a built TileLynx wheel on a Linux NVIDIA host. The image uses the
[TileOPs development stage](https://github.com/tile-ai/TileOPs/blob/6ddcb0fa4eca5d422ab175df0fa7a5208f788453/.github/runner/README.md)
with the same runtime layers as the H200 CI runner. The [Dockerfile](Dockerfile)
pins the base by digest and checks CUDA 13.2, PyTorch 2.14.0+cu132, TileLang
0.1.16 and NumPy 2.2.6. It adds Matplotlib and Playwright with Chromium.
The image contains no TileLynx checkout, test wheel or GitHub runner agent.

## Build and check a wheel

Use Docker with NVIDIA Container Toolkit and a compatible driver. Run the
commands from the repository root. Choose an available host GPU and a new
output directory for each run.

```bash
docker build -t tilelynx-ci:cuda13.2-torch2.14-tilelang0.1.16 docker
python -m pip install build
python tests/validate_package.py --output artifacts/package
wheel=$(realpath artifacts/package/dist/tilelynx-*.whl)
gpu=0
bash docker/run.sh smoke "$gpu" "$wheel" artifacts/smoke
```

Use an existing wheel by setting `wheel` to its absolute path and skipping
the package build. Set `TILELYNX_IMAGE` to run a different local build.
The launcher resolves the image to its ID, exposes one GPU as device 0 and
installs the wheel into a temporary directory with networking disabled.
It mounts only the wheel, examples, tests and optional TileOPs checkout
read-only. The only writable host mount is the new output directory.
`run.log` records the image ID, wheel SHA-256, host GPU index and versions.

The smoke test checks GEMM, source-linked IR and both shared and fragment
plots. It opens `smoke/gemm-report/report.html` in Chromium offline and
saves `layout.png`. The smoke test uses only the examples in this checkout.

## Extended GPU tests

Run the GPU and TileOPs suites from a matching validation checkout. Set
`TILELYNX_VALIDATION_DIR` if it is outside the default sibling directory.

```bash
git clone --single-branch --branch validation https://github.com/tile-ai/TileLynx.git ../TileLynx-validation
export TILELYNX_VALIDATION_DIR="$(realpath ../TileLynx-validation)"
bash docker/run.sh gpu "$gpu" "$wheel" artifacts/gpu
```

These checks exercise nonfinite values and casts, access capture, targeted
CTA replay, six provenance scenarios and browser navigation. Use the
[dedicated tests](https://github.com/tile-ai/TileLynx/blob/validation/tests/README.md#targeted-gpu-and-browser-checks) for
additional synchronization and hardware-specific coverage.

## Fixed TileOPs workloads

Use a clean standalone clone with a local `.git` directory. Use the
[revision in the catalog](https://github.com/tile-ai/TileLynx/blob/validation/tests/tileops/cases/repository.md) even when
testing a newer TileLynx wheel.

```bash
git clone https://github.com/tile-ai/TileOPs.git ../tileops-fixed
git -C ../tileops-fixed checkout --detach 6ddcb0fa4eca5d422ab175df0fa7a5208f788453
ops=$(realpath ../tileops-fixed)
bash docker/run.sh tileops "$gpu" "$wheel" artifacts/one "$ops" --case abs-fp16
bash docker/run.sh tileops "$gpu" "$wheel" artifacts/full "$ops" --timeout 2700
```

Repeat `--case` to select more workloads. Omitting it runs the full catalog.
The default is one worker. Increase `--jobs` only when GPU and host memory
permit. Reserve space for snapshots and reports on the output filesystem.
See `tileops/summary.json` and `tileops/results.json` under the run directory.
A partial run covers only its selected workloads. See the
[acceptance criteria](https://github.com/tile-ai/TileLynx/blob/validation/tests/tileops/README.md#whole-manifest-fixed-op-catalog).
