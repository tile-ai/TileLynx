"""CUDA runtime setup and isolated worker execution."""

import ctypes
import importlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

from .instrument import digest


def save_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def printf_capacity():
    # CUDA driver API avoids resolving a second, incompatible libcudart.
    cuda = ctypes.CDLL("libcuda.so.1")
    cuda.cuCtxSetLimit.argtypes = [ctypes.c_int, ctypes.c_size_t]
    cuda.cuCtxGetLimit.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.c_int]
    size = ctypes.c_size_t()
    status = cuda.cuCtxSetLimit(1, 64 * 1024 * 1024)
    status_get = cuda.cuCtxGetLimit(ctypes.byref(size), 1)
    if status or status_get:
        raise RuntimeError(
            f"failed to configure CUDA printf FIFO: CUDA statuses {status}/{status_get}"
        )
    if size.value < 64 * 1024 * 1024:
        raise RuntimeError("CUDA printf FIFO is below capture budget")
    return size.value


def configure_runtime(folder):
    import torch
    import tilelang

    torch.manual_seed(1234)
    torch.cuda.manual_seed_all(1234)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.init()
    torch.empty(1, device="cuda")  # Make PyTorch's primary context current on this host thread.
    fifo = printf_capacity()
    # Resolve the public callable: newer releases use backend-specific modules.
    print_mod = importlib.import_module(tilelang.language.print.__module__)
    helper_hash = digest(Path(print_mod.__file__).read_bytes())
    from tilelang.env import TILELANG_TEMPLATE_PATH

    headers = ("reduce.h", "intrin.h", "barrier.h")
    actual_headers = {
        name: digest((Path(TILELANG_TEMPLATE_PATH) / "tl_templates" / "cuda" / name).read_bytes())
        for name in headers
    }
    nvcc = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")) / "bin" / "nvcc"
    nvcc_version = subprocess.run(
        [str(nvcc), "--version"], capture_output=True, text=True, check=True
    ).stdout.strip()
    save_json(
        folder / "environment.json",
        dict(
            tilelang=tilelang.__version__,
            tilelang_path=tilelang.__file__,
            print_helper_sha256=helper_hash,
            torch=torch.__version__,
            cuda=torch.version.cuda,
            device=torch.cuda.get_device_name(0),
            printf_fifo_bytes=fifo,
            cache_disabled=True,
            headers=actual_headers,
            nvcc=str(nvcc),
            nvcc_version=nvcc_version,
        ),
    )
    return torch, tilelang


def subprocess_worker(folder, timeout, sanitizer=None, *, command_name):
    command = [sys.executable, "-m", "tilelynx", command_name, str(folder)]
    if sanitizer:
        command = [
            "compute-sanitizer",
            "--tool",
            sanitizer,
            "--error-exitcode",
            "86",
            "--log-file",
            str(folder / f"{sanitizer}.log"),
        ] + command
    save_json(folder / "command.json", command)
    with (
        (folder / "stdout.log").open("w", encoding="utf-8") as out,
        (folder / "stderr.log").open("w", encoding="utf-8") as err,
    ):
        process = subprocess.Popen(
            command,
            stdout=out,
            stderr=err,
            start_new_session=True,
            env=dict(os.environ, PYTHONIOENCODING="utf-8"),
        )
        try:
            status = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            save_json(folder / "process.json", dict(returncode=process.returncode, timeout=True))
            raise RuntimeError(f"worker timed out after {timeout}s: {folder}")
    save_json(folder / "process.json", dict(returncode=status, timeout=False))
    if status:
        raise RuntimeError(f"worker exited {status}; see {folder / 'stderr.log'}")
