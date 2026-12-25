"""Offline reference analysis of complete captures, without TileLang or GPU use."""

from contextlib import contextmanager
import hashlib
import json
import sys
import types
import uuid


def save(path, data):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temp.replace(path)


def manifest(folder):
    return {
        str(p.relative_to(folder)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }


@contextmanager
def load_provider(source, path):
    name = "_tldbg_user_reference_" + uuid.uuid4().hex
    module = types.ModuleType(name)
    module.__file__ = str(path)
    module.__package__ = ""
    sys.modules[name] = module
    try:
        exec(compile(source, str(path), "exec"), module.__dict__)
        function = getattr(module, "reference", None)
        if not callable(function):
            raise ValueError("provider must define callable reference(inputs, points)")
        yield function
    finally:
        sys.modules.pop(name, None)
