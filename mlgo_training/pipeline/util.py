"""Small helpers: hashing, timestamps, logged subprocess execution."""

import datetime
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path


def now_iso() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def sha256_of(obj) -> str:
    """Stable short hash of any JSON-serializable object."""
    data = json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(data).hexdigest()[:16]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def file_identity(path: Path) -> dict:
    """Cheap identity for large binaries (path + size + mtime)."""
    st = os.stat(path)
    return {"path": str(path), "size": st.st_size, "mtime": int(st.st_mtime)}


class StageFailure(Exception):
    def __init__(self, stage: str, returncode: int, log_path: Path):
        super().__init__(
            f"stage '{stage}' failed with exit code {returncode}, see log: {log_path}")
        self.stage = stage
        self.returncode = returncode
        self.log_path = log_path


def run_logged(cmd, log_path: Path, cwd=None, env=None, echo=True,
               abort_check=None) -> float:
    """Run a command, streaming output to a log file (and optionally stdout).

    abort_check, if given, is called with each output line; when it returns a
    non-None reason string the process is killed and AbortedByWatchdog raised.
    Returns duration in seconds; raises CalledProcessError on failure.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    abort_reason = None
    with open(log_path, "w") as log:
        log.write(f"# started : {now_iso()}\n")
        log.write(f"# cwd     : {cwd}\n")
        log.write("# command : " + " ".join(str(c) for c in cmd) + "\n\n")
        log.flush()
        proc = subprocess.Popen(
            [str(c) for c in cmd], cwd=cwd, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1)
        for line in proc.stdout:
            log.write(line)
            if echo:
                print(line, end="", flush=True)
            if abort_check and abort_reason is None:
                abort_reason = abort_check(line)
                if abort_reason is not None:
                    log.write(f"\n# ABORTED by pipeline watchdog: {abort_reason}\n")
                    proc.kill()
                    break
        proc.wait()
        duration = time.time() - t0
        log.write(f"\n# finished: {now_iso()} (exit={proc.returncode}, {duration:.1f}s)\n")
    if abort_reason is not None:
        raise AbortedByWatchdog(abort_reason)
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd)
    return duration


class AbortedByWatchdog(Exception):
    pass
