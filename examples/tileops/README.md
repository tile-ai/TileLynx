# External TileOPs integration

These fixtures import Softmax, RMSNorm and RoPE from an explicit TileOPs checkout,
without copying rewritten kernels into this repository. [manifest.json](manifest.json)
records the tested revision and 21 shape/path/dtype combinations. Check out
`95ba6cae78856ec2f610535fde3d44df198d39e8` in a dedicated Git working tree.
The driver reads the commit and local changes to record the kernel source.

```bash
python examples/tileops/capture.py --tileops /path/to/TileOPs \
  --case softmax-tiled-float32 --output artifacts/softmax-capture --sanitizer racecheck
python tests/validate_source_engine.py --tileops /path/to/TileOPs \
  --output artifacts/source-matrix --sanitizers
```

Run from the repository root on Linux/H200 with the required upstream
dependencies. Output directories must be new. Imported TileOPs module paths are
checked to avoid accidentally using a different installed checkout. Drivers
invoke upstream kernel factories, not an operator autotuning benchmark.

Softmax and RMSNorm fixtures observe intermediate fragments. The RoPE fixture
observes input `x` before `T.Parallel`. Fixture `monitor.json` and `access.json` files describe intended
source anchors, not directly executable CLI monitors. `capture.py` generates the
actual source/point configuration. The product itself uses user-selected lines.

| Family | Cases |
| --- | --- |
| Softmax | N=256/257 and N=513 with tile_n=256; FP16/BF16/FP32 |
| RMSNorm | N=256/257; FP16/BF16/FP32 |
| RoPE | 32×64 and 16×128; FP16/BF16/FP32 |

Outputs include the generated monitor, baseline/instrumented captures and
independent CPU reference analysis. References are fixture code using real
inputs, not automatically derived by the product. Mismatches retain analysis
and return nonzero.

These integration fixtures use the revision in `manifest.json`. The
[fixed Op tests](../../tests/tileops/README.md) use a separate pinned revision.
For nested control flow, see the [nested samples](nested/README.md).

Upstream-derived examples retain [LICENSE.TileOps](../LICENSE.TileOps).
