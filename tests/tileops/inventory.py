"""Pinned upstream identity and a source-file denominator; no GPU imports."""

import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def implementation_hashes():
    """Identify the imported runtime and the exact validation scripts used for this run."""
    import tilelynx

    package = Path(tilelynx.__file__).resolve().parent
    scripts = Path(__file__).resolve().parent
    return {
        f"{name}/{file.relative_to(base).as_posix()}": sha(file)
        for name, base in (("tilelynx", package), ("tests/tileops", scripts))
        for file in sorted(base.rglob("*"))
        if file.suffix in {".py", ".html", ".js", ".css"} and file.is_file()
    }


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def attach(root):
    root = Path(root).resolve()
    if git(root, "status", "--porcelain"):
        raise ValueError("Use a clean, pinned TileOPs checkout")
    source = root / "src"
    sys.path.insert(0, str(source))
    import tileops

    if not Path(tileops.__file__).resolve().is_relative_to(source):
        raise ValueError("A different TileOPs checkout is imported")
    return root


def inventory(root):
    rows = []
    for name in git(root, "ls-files", "src/tileops/_kernels").splitlines():
        if not name.endswith(".py"):
            continue
        tree = ast.parse((root / name).read_text(encoding="utf-8"))
        definitions = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            for deco in node.decorator_list:
                deco = deco.func if isinstance(deco, ast.Call) else deco
                if (
                    isinstance(deco, ast.Attribute)
                    and deco.attr == "prim_func"
                    or isinstance(deco, ast.Name)
                    and deco.id == "prim_func"
                ):
                    definitions.append(dict(name=node.name, line=node.lineno))
                    break
        if definitions:
            rows.append(dict(path=name, sha256=sha(root / name), definitions=definitions))
    if not rows:
        raise ValueError("No prim_func files; refusing an empty denominator")
    return rows
