"""Bound each GPU subprocess and terminate its own descendants on timeout."""

import os
import signal
import subprocess
from inventory import save


def run(argv, folder, label, env, timeout, cwd, accepted=(0,)):
    save(folder / (label + "-command.json"), argv)
    with (folder / (label + ".log")).open("w") as stream:
        process = subprocess.Popen(
            argv, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise TimeoutError(f"{label}: exceeded {timeout}s; subprocess group terminated")
    if code not in accepted:
        lines = (folder / (label + ".log")).read_text(errors="replace").splitlines()
        raise RuntimeError(f"{label}: exit {code}; " + "\n".join(lines[-12:]))
