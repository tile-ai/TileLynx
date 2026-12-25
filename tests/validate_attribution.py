"""Exercise single-coordinate replay and offline verification on a CUDA host."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from tilelynx.analysis import manifest

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--small", type=Path, help="Also replay the full validate_writebacks.py output"
    )
    args = parser.parse_args()
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=False)

    def check(name, *cmd, code=0, drift=False, transform=False):
        env = dict(
            os.environ, TLD_TEST_DRIFT=str(int(drift)), TLD_TEST_TRANSFORM=str(int(transform))
        )
        proc = subprocess.run(
            [sys.executable, "-m", "tilelynx", *map(str, cmd)],
            env=env,
            text=True,
            capture_output=True,
            timeout=420,
        )
        log = folder / (name + ".log")
        log.write_text(proc.stdout + proc.stderr, encoding="utf-8")
        if proc.returncode != code:
            raise RuntimeError(f"{name}: expected {code}, got {proc.returncode}, see {log}")
        print(name, proc.returncode, flush=True)

    example = ROOT / "examples/unified/targeted_copy.py"
    # Keep the same source bytes for both invocations. Change one *unqueried*
    # input to prove replay checks the whole launch, even for an identical NaN.
    driver = folder / example.name
    fixture = example.read_text().replace(
        "    kernel = tilelang.compile(main,",
        """    import os
    compiled = main.with_attr('tld_test_change', 1) if int(os.environ['TLD_TEST_TRANSFORM']) else main
    kernel = tilelang.compile(compiled,""",
    )
    driver.write_text(
        fixture.replace(
            "        second = kernel(data)",
            """        data[0, 1] = 1 + int(os.environ['TLD_TEST_DRIFT'])
        second = kernel(data)""",
        ),
        encoding="utf-8",
    )
    monitor = folder / "targeted_copy.json"
    shutil.copyfile(example.with_suffix(".json"), monitor)
    capture, location, replay = [folder / n for n in ("capture", "location", "replay")]
    check(
        "run",
        "run",
        driver,
        "--monitor",
        monitor,
        "--layout",
        "--ir-provenance",
        "--output",
        capture,
    )
    check(
        "locate",
        "locate",
        capture,
        "--launch",
        1,
        "--target",
        "output:0",
        "--output",
        location,
        code=2,
    )
    command = (
        "attribute",
        capture,
        "--location",
        location,
        "--driver",
        driver,
        "--coordinate",
        4095,
        2051,
    )
    check("attribute", *command, "--capacity", 1, "--output", replay)
    result = read(replay / "attribution.json")
    writes = result["writes"]
    assert result["reproduction"] == "exact" and result["target"]["launch"] == 1
    assert writes["hits"] == 1 and writes["coverage"] == "complete"
    assert writes["status"] == "unique_cta" and writes["ctas"] == [[128, 255, 0]]
    (candidate,) = writes["candidates"]
    assert candidate["representative"] and candidate["origin"] == [4080, 2048]
    assert (
        candidate["extent"] == [16, 16]
        and driver.read_text().splitlines()[candidate["line"] - 1].strip()
        == "T.copy(tile, C[by * 16, bx * 16])"
    )
    report = ("report", capture, "--location", location, "--attribution")
    check("report", *report, replay, "--output", folder / "report")
    linked = folder / "report/evidence/attributions/0/attribution.json"
    assert read(linked) == result
    check("drift", *command, "--output", folder / "drift", code=1, drift=True)
    failure = read(folder / "drift/failure.json")
    assert failure["status"] == "invalid_replay" and "before" in failure["reason"]
    assert not (folder / "drift/attribution.json").exists()
    check("transform", *command, "--output", folder / "transform", code=1, transform=True)
    failure = read(folder / "transform/failure.json")
    assert failure["status"] == "invalid_replay" and "different PrimFunc" in failure["reason"]
    assert not (folder / "transform/attribution.json").exists()

    # An internally inconsistent log must fail even with refreshed file hashes.
    bad = folder / "damaged"
    shutil.copytree(replay, bad)
    observed = read(bad / "observed.json")
    observed["records"][0][0] = 0
    (bad / "observed.json").write_text(json.dumps(observed))
    receipt = read(bad / "manifest.json")
    receipt["files"]["observed.json"] = manifest(bad)["observed.json"]
    (bad / "manifest.json").write_text(json.dumps(receipt))
    check("damaged", *report, bad, "--output", folder / "bad-report", code=1)
    assert "missing slot" in (folder / "damaged.log").read_text()
    if args.small:
        for case in read(args.small / "summary.json"):
            name = case["case"]
            kind = "repeat" if name == "truncated" else name
            refused = name in {"inactive", "pipeline", "alias"}
            code = 1 if refused else 3 if name == "truncated" else 0
            out = folder / name
            check(
                name,
                "attribute",
                args.small / name,
                "--location",
                args.small / f"{name}-1-location",
                "--driver",
                ROOT / "examples/unified/writebacks.py",
                "--output",
                out,
                "--capacity",
                2 if name == "truncated" else 64,
                "--",
                "--case",
                kind,
                code=code,
            )
            if refused:
                assert not (out / "attribution.json").exists()
                reason = {
                    "inactive": "unresolved or inactive writeback destination",
                    "pipeline": "unsupported writeback execution scope",
                    "alias": "ambiguous output storage or overlapping target",
                }[name]
                log = out / "stderr.log" if name == "inactive" else folder / f"{name}.log"
                assert reason in log.read_text(encoding="utf-8")
                continue
            result = read(out / "attribution.json")
            assert result["reproduction"] == "exact"
            writes = result["writes"]
            if name == "truncated":
                assert writes["status"] == "truncated" and writes["hits"] == 8
                assert len(writes["candidates"]) == 2
            else:
                expected = case["launches"][1]
                assert writes["status"] == expected["status"]
                assert sorted(writes["ctas"]) == sorted(expected["ctas"])


if __name__ == "__main__":
    main()
