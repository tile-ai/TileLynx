"""Build an sdist/wheel and validate an isolated offline installation."""

import argparse
from email.parser import BytesParser
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile

from run_cpu import OFFLINE_SUITES

ROOT = Path(__file__).resolve().parents[1]


def check_description(metadata):
    # The package index displays the message body from wheel METADATA.
    description = metadata.replace(b"\r\n", b"\n").partition(b"\n\n")[2]
    if description.rstrip() != (ROOT / "README.md").read_bytes().replace(b"\r\n", b"\n").rstrip():
        raise ValueError("Package description differs from README.md")


def check_upgrade(run, folder, previous, wheel, version):
    """Exercise pip's normal replacement path, including same-version skips."""
    env = folder / "upgrade"
    run("upgrade-venv", [sys.executable, "-m", "venv", env])
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    pip = [python, "-m", "pip", "install", "--no-index", "--no-deps"]
    for label, flags in [("direct", []), ("upgrade", ["--upgrade"])]:
        run(label + "-previous", [*pip, previous])
        before = run(label + "-before", [python, "-m", "tilelynx", "--version"]).strip()
        if before == "TileLynx " + version:
            raise ValueError(
                "Previous and candidate wheels have the same version; bump the release version"
            )
        run(label + "-install", [*pip, *flags, wheel])
        run(
            label + "-verify",
            [
                python,
                "-c",
                """
import importlib.metadata, sys, zipfile
from pathlib import Path
import tilelynx
assert tilelynx.__version__ == importlib.metadata.version('tilelynx') == sys.argv[2]
root = Path(tilelynx.__file__).resolve().parent
with zipfile.ZipFile(sys.argv[1]) as archive:
    files = {n for n in archive.namelist() if n.startswith('tilelynx/') and not n.endswith('/')}
    assert files == {p.relative_to(root.parent).as_posix() for p in root.rglob('*')
                     if p.is_file() and '__pycache__' not in p.parts}
    for name in files:
        assert (root.parent / name).read_bytes() == archive.read(name), name
print(tilelynx.__version__, len(files), 'runtime files verified')
""",
                wheel,
                version,
            ],
        )
    return before


def export_sources(target):
    """Build a clean Git snapshot, or check an unpacked source release locally."""
    if (ROOT / ".git").exists():

        def git(*args):
            return subprocess.check_output(["git", *args], cwd=ROOT)

        if git("status", "--porcelain"):
            raise ValueError("Commit changes or remove untracked files before release validation")
        revision = git("rev-parse", "HEAD").decode().strip()
        with zipfile.ZipFile(io.BytesIO(git("archive", "--format=zip", revision))) as source:
            source.extractall(target)
        paths = git("ls-tree", "-rz", "--name-only", revision).decode().split("\0")[:-1]
        return revision, {name: (target / name).read_bytes() for name in paths}

    files = {}
    for path in ROOT.rglob("*"):
        name = path.relative_to(ROOT).as_posix()
        if "/" in name and not name.startswith(
            ("docs/", "docker/", "tests/", "examples/", "src/tilelynx/", ".github/")
        ):
            continue
        if (
            path.is_file()
            and name not in {"PKG-INFO", "setup.cfg"}
            and "__pycache__" not in path.parts
        ):
            files[name] = path.read_bytes()
            (target / name).parent.mkdir(parents=True, exist_ok=True)
            (target / name).write_bytes(files[name])
    return None, files


def compare_files(label, expected, entries):
    missing = set(expected)
    for name, data in entries:
        if name not in missing or expected[name] != data:
            raise ValueError(f"{label}: unexpected, duplicate or changed file {name}")
        missing.remove(name)
    if missing:
        raise ValueError(f"{label}: missing files {sorted(missing)}")


def write_release_files(wheel, source, files, version, run):
    prefix = f"TileLynx-{version}"
    bundle = wheel.parent / (prefix + "-source.zip")
    with zipfile.ZipFile(bundle, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in sorted(files.items()):
            archive.writestr(prefix + "/" + name, data)
    with zipfile.ZipFile(bundle) as archive, tempfile.TemporaryDirectory() as temporary:
        compare_files(
            "ZIP",
            {prefix + "/" + k: v for k, v in files.items()},
            ((i.filename, archive.read(i)) for i in archive.infolist()),
        )
        archive.extractall(temporary)
        run("archive-docs", [sys.executable, "tests/test_docs.py"], Path(temporary) / prefix)
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (wheel, source, bundle)}
    (wheel.parent / "SHA256SUMS").write_text(
        "".join(f"{digest}  {name}\n" for name, digest in hashes.items()),
        encoding="utf-8",
        newline="\n",
    )
    return hashes


def main():
    if not __debug__:
        raise RuntimeError("Run validation without Python optimization")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--upgrade-from",
        type=Path,
        help="Previous wheel to replace by direct install and --upgrade",
    )
    parser.add_argument(
        "--capture", type=Path, help="Optional existing capture for real CLI replay"
    )
    parser.add_argument("--launch", type=int, default=0)
    parser.add_argument("--target", default="parameter:2")
    args = parser.parse_args()
    capture = args.capture.resolve() if args.capture else None
    folder = Path(args.output).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    env.pop("PYTHONPATH", None)
    records = []
    working = folder

    def run(name, command, cwd=None):
        result = subprocess.run(
            [str(x) for x in command],
            cwd=cwd or working,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        log = result.stdout + result.stderr
        (folder / (name + ".log")).write_text(log, encoding="utf-8")
        records.append(dict(check=name, returncode=result.returncode))
        (folder / "commands.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
        print(name + ": " + str(result.returncode), flush=True)
        if result.returncode:
            print(log, file=sys.stderr)
            raise RuntimeError("Check failed; see " + str(folder / (name + ".log")))
        return log

    # Default build makes the wheel from the sdist, detecting missing source assets.
    with tempfile.TemporaryDirectory() as temporary:
        revision, files = export_sources(Path(temporary))
        run("build", [sys.executable, "-m", "build", "--outdir", folder / "dist", temporary])
    (wheel,) = (folder / "dist").glob("*.whl")
    (source,) = (folder / "dist").glob("*.tar.gz")
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        raw_metadata = archive.read(next(n for n in names if n.endswith(".dist-info/METADATA")))
        check_description(raw_metadata)
        metadata = BytesParser().parsebytes(raw_metadata)
        version = metadata["Version"]
        assert metadata["License-Expression"] == "MIT" and metadata["Name"] == "tilelynx"
        assert {n.split("/")[0] for n in names if ".dist-info/" not in n} == {"tilelynx"}
        scripts = archive.read(
            next(n for n in names if n.endswith(".dist-info/entry_points.txt"))
        ).decode()
        assert "tilelynx = tilelynx.cli:main" in scripts and "tilelang-debugger" not in scripts
        for suffix in ("/licenses/LICENSE", "/licenses/examples/LICENSE.TileOps"):
            assert any(n.endswith(suffix) for n in names), suffix
        runtime = {k[4:]: v for k, v in files.items() if k.startswith("src/tilelynx/")}
        compare_files(
            "wheel",
            runtime,
            (
                (i.filename, archive.read(i))
                for i in archive.infolist()
                if i.filename.startswith("tilelynx/")
            ),
        )
    with tarfile.open(source) as archive:

        def entries():
            for item in archive:
                if item.isdir():
                    continue
                name = item.name.removeprefix(source.name.removesuffix(".tar.gz") + "/")
                if not item.isfile():
                    raise ValueError(f"Invalid source entry: {name}")
                if name not in {"PKG-INFO", "setup.cfg"} and not name.startswith(
                    "src/tilelynx.egg-info/"
                ):
                    yield name, archive.extractfile(item).read()

        compare_files("sdist", files, entries())
        check_description(
            archive.extractfile(source.name.removesuffix(".tar.gz") + "/PKG-INFO").read()
        )
        for member in archive.getmembers():
            if member.isfile() and member.name.endswith((".md", ".json", ".py", ".toml", ".svg")):
                raw = archive.extractfile(member).read()
                assert not re.search(
                    rb"/(?:data/home|root)/[\w.-]+|[A-Za-z]:[\\/]+Users[\\/]+[\w.-]+", raw
                ), member.name
    previous = (
        check_upgrade(run, folder, args.upgrade_from.resolve(), wheel, version)
        if args.upgrade_from
        else None
    )
    run("venv", [sys.executable, "-m", "venv", folder / "venv"])
    binary = folder / "venv" / ("Scripts" if os.name == "nt" else "bin")
    python = binary / ("python.exe" if os.name == "nt" else "python")
    cli = binary / ("tilelynx.exe" if os.name == "nt" else "tilelynx")
    run("install", [python, "-m", "pip", "install", "--no-deps", wheel])
    with tempfile.TemporaryDirectory(prefix="tilelynx-installed-") as temporary:
        working = Path(temporary)
        probe = """
import importlib.util
from importlib.metadata import version
from pathlib import Path
import tilelynx
assert tilelynx.__version__ == version("tilelynx")
assert "site-packages" in Path(tilelynx.__file__).parts
for name in ("torch", "tilelang", "tvm", "tilelang_debugger"):
    assert importlib.util.find_spec(name) is None
print("TileLynx", tilelynx.__version__)
"""
        expected = "TileLynx " + version
        assert run("isolation", [python, "-c", probe]).strip() == expected
        assert run("version", [cli, "--version"]).strip() == expected
        assert run("module-version", [python, "-m", "tilelynx", "--version"]).strip() == expected
        for command in ([], ["run"], ["analyze"], ["locate"], ["attribute"], ["report"]):
            run("help-" + (command[0] if command else "cli"), [cli, *command, "--help"])
        assert "--engine" not in (folder / "help-run.log").read_text(encoding="utf-8")
        # Copy offline tests out of the checkout: imports must resolve to the wheel.
        external = working / "offline-tests"
        external.mkdir()
        count = 0
        for name in OFFLINE_SUITES:
            file = ROOT / "tests" / name
            shutil.copy2(file, external / file.name)
            log = run(
                file.stem,
                [python, "-m", "unittest", "discover", "-s", external, "-p", file.name, "-v"],
            )
            match = re.search(r"Ran (\d+) tests?", log)
            assert match and int(match[1]) > 0 and "skipped" not in log, file.name
            count += int(match[1])
        if capture:
            location, report = folder / "location", folder / "report"
            select = ["--launch", args.launch, "--target", args.target]
            run("locate-replay", [cli, "locate", capture, *select, "--output", location])
            run(
                "report-replay",
                [cli, "report", capture, "--location", location, "--output", report],
            )
            assert (report / "report.html").is_file()
    hashes = write_release_files(wheel, source, files, version, run)
    summary = dict(
        status="passed",
        python=sys.version,
        offline_tests=count,
        wheel_sha256=hashes[wheel.name],
        sdist_sha256=hashes[source.name],
        release_sha256=hashes,
        description="match",
        source_assets="match",
        source_commit=revision,
        test_catalogs="external",
        license="MIT",
        upgrade_from=previous,
        cli_replay=bool(capture),
        gpu_execution=False,
    )
    (folder / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
