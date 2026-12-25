"""Exercise every FP8 byte through source instrumentation and device printf."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

KERNEL = """import tilelang
import tilelang.language as T

def build(dtype):
    @T.prim_func
    def main(x: T.Tensor((256,), dtype), y: T.Tensor((256,), dtype), z: T.Tensor((256,), 'float32')):
        with T.Kernel(1, threads=32):
            for i in T.serial(256):
                v = x[i]
            T.copy(x, y)
            T.copy(x, z)
    return tilelang.compile(main, out_idx=[1, 2], target='cuda')
"""

DRIVER = """import torch
from kernel import build
for frontend_dtype, dtype in FORMATS:
    x = torch.arange(256, dtype=torch.uint8).view(getattr(torch, dtype)).cuda()
    y, z = build(frontend_dtype)(x)
    torch.cuda.synchronize()
    assert torch.equal(y.view(torch.uint8), x.view(torch.uint8))
    torch.testing.assert_close(z, x.float(), rtol=0, atol=0, equal_nan=True)
    assert torch.equal(torch.signbit(z[x.float() == 0]), torch.signbit(x.float()[x.float() == 0]))
"""


def verify(folder):
    formats_file = folder.parent / "formats.json"
    formats = (
        json.loads(formats_file.read_text())
        if formats_file.exists()
        else [["float8_e4m3fn", "float8_e4m3fn"], ["float8_e5m2", "float8_e5m2"]]
    )
    records = [json.loads(line) for line in (folder / "records.jsonl").read_text().splitlines()]
    expected = {
        (launch, bits, dtype) for launch, (_, dtype) in enumerate(formats) for bits in range(256)
    }
    actual = {(r["launch"], r["bits"], r["dtype"]) for r in records}
    if (
        len(records) != len(formats) * 256
        or actual != expected
        or any(r["bits"] != r["coordinates"][0] for r in records)
    ):
        raise AssertionError("FP8 print bits do not preserve every input byte")
    result = dict(
        passed=True,
        records=len(records),
        formats=formats,
        coverage="all 256 byte patterns, including NaN, Inf, signed zero and subnormals",
    )
    (folder / "fp8-verification.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-existing", action="store_true")
    parser.add_argument("--include-e4m3-alias", action="store_true")
    args = parser.parse_args()
    folder = args.output.resolve()
    if args.verify_existing:
        print(json.dumps(verify(folder), indent=2))
        return
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "kernel.py").write_text(KERNEL)
    formats = [("float8_e4m3fn", "float8_e4m3fn"), ("float8_e5m2", "float8_e5m2")]
    if args.include_e4m3_alias:
        formats.append(("float8_e4m3", "float8_e4m3fn"))
    (folder / "formats.json").write_text(json.dumps(formats))
    (folder / "driver.py").write_text(DRIVER.replace("FORMATS", repr(formats)))
    monitor = dict(
        schema=3,
        source=str(folder / "kernel.py"),
        points=[
            dict(id="bits", line=9, when="after", buffer="v", block=[0, 0, 0], thread=0, loops=[])
        ],
    )
    (folder / "monitor.json").write_text(json.dumps(monitor))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu))
    subprocess.run(
        [
            sys.executable,
            "-m",
            "tilelynx",
            "run",
            str(folder / "driver.py"),
            "--source",
            str(folder / "kernel.py"),
            "--monitor",
            str(folder / "monitor.json"),
            "--output",
            str(folder / "capture"),
            "--timeout",
            "240",
        ],
        env=env,
        check=True,
    )
    print(json.dumps(verify(folder / "capture"), indent=2))


if __name__ == "__main__":
    main()
