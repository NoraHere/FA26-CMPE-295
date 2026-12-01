"""Run untrusted Python (candidate + tests) in a throw-away process.  Standard library only.

Mirrors Pavan's harness (refs/pavan/q-judge/qjudge/exp8_code/codesandbox.py and codebank.program):
  program = fixed prelude imports + task imports + candidate + test (+ call), run as one file;
  status: pass (exit 0) | fail (last stderr line starts with AssertionError) | error | timeout.
Differences, on purpose: this PC's python3 and its numpy instead of the HPC venv, and a finer
`kind` for the failure.

Isolation, strongest available (reported in `isolation()`):
  * bubblewrap, if it works here: no network and no home directory (only /usr and numpy's
    site-packages are visible, read-only); private /tmp and /work; cleared environment.
  * always: fresh `python3 -I -B` process in its own session, temp directory outside the
    workspace (system temp), prlimit address-space / CPU / file-size / open-files / process limits,
    wall-clock timeout then SIGKILL of the whole process group, empty environment.
Candidate programs are never imported into the calling process.
"""
from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from functools import lru_cache

MEM_MB = 4096
FSIZE_MB = 64
NOFILE = 256
NPROC = 1024
PRELUDE = "import math\nimport re\nimport heapq\nimport collections\nfrom typing import *\n"


def _site_with_numpy() -> str | None:
    try:
        import numpy
        return os.path.dirname(os.path.dirname(numpy.__file__))
    except Exception:
        return None


SITE = _site_with_numpy()


@lru_cache(maxsize=1)
def _bwrap_ok() -> bool:
    if not shutil.which("bwrap"):
        return False
    try:
        p = subprocess.run(["bwrap", "--unshare-all", "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib",
                            "--symlink", "usr/lib64", "/lib64", "--proc", "/proc", "--dev", "/dev",
                            "/usr/bin/true"], capture_output=True, timeout=10)
        return p.returncode == 0
    except Exception:
        return False


def isolation() -> str:
    return "bwrap(no network, no home)+prlimit" if _bwrap_ok() else "prlimit only (no network isolation)"


def numpy_available() -> bool:
    return SITE is not None


def program(imports: str, candidate: str, test: str, call: str = "") -> str:
    """Same layout as codebank.program(): prelude, task imports, candidate, test, call."""
    site = f"import sys\nsys.path.insert(0, {SITE!r})\n" if SITE else ""
    return f"{site}{PRELUDE}{imports}\n{candidate}\n\n{test}\n{call}"


def _classify(returncode: int, stderr: str) -> tuple[str, str]:
    last = stderr.strip().splitlines()[-1] if stderr.strip() else ""
    if returncode == 0:
        return "pass", "ok"
    if last.startswith("AssertionError"):
        return "fail", "assertion"
    exc = last.split(":")[0].strip() if last else ""
    if exc.endswith(("Error", "Exception", "Interrupt")) or exc in ("RecursionError", "StopIteration"):
        return "error", exc
    return "error", f"killed({returncode})" if returncode < 0 else f"exit({returncode})"


def run(prog: str, timeout_s: float = 10.0, mem_mb: int = MEM_MB) -> dict:
    work = tempfile.mkdtemp(prefix="qjv_")
    try:
        with open(os.path.join(work, "prog.py"), "w", encoding="utf-8") as fh:
            fh.write(prog)
        cpu = max(1, int(timeout_s) + 1)
        lim = ["/usr/bin/prlimit", f"--as={mem_mb << 20}", f"--cpu={cpu}", f"--fsize={FSIZE_MB << 20}",
               f"--nofile={NOFILE}", f"--nproc={NPROC}", "--"]
        py = ["/usr/bin/python3", "-I", "-B"]
        env = {"PATH": "/usr/bin", "HOME": "/work", "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1",
               "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "LC_ALL": "C.UTF-8"}
        if _bwrap_ok():
            cmd = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
                   "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
                   "--symlink", "usr/bin", "/bin", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
            if SITE and not SITE.startswith("/usr/"):
                cmd += ["--ro-bind", SITE, SITE]
            cmd += ["--bind", work, "/work", "--chdir", "/work"]
            for k, v in env.items():
                cmd += ["--setenv", k, v]
            cmd += ["--"] + lim + py + ["/work/prog.py"]
            popen_env = {}
        else:
            cmd = lim + py + [os.path.join(work, "prog.py")]
            popen_env = {**env, "HOME": work}
        t = time.time()
        p = subprocess.Popen(cmd, cwd=work, env=popen_env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, start_new_session=True)
        try:
            out, err = p.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.communicate()
            return {"status": "timeout", "kind": "timeout", "seconds": round(time.time() - t, 3), "stderr": ""}
        err = err.decode("utf-8", "replace")[-600:]
        status, kind = _classify(p.returncode, err)
        return {"status": status, "kind": kind, "returncode": p.returncode,
                "seconds": round(time.time() - t, 3), "stderr": err}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def selftest() -> int:
    probes = {
        "pass": ("assert 1 + 1 == 2", "pass"), "assert_fail": ("assert 1 + 1 == 3", "fail"),
        "exception": ("1 / 0", "error"), "loop": ("while True: pass", "timeout"),
        "memory": ("x = bytearray(8 << 30)", "error"),
        "network": ("import socket\ns = socket.socket(); s.settimeout(3)\ns.connect(('1.1.1.1', 80))", None),
        "home": ("import os\nos.listdir(os.path.expanduser('~/.ssh'))", None),
        "numpy": ("import numpy as np\nassert np.allclose(np.ones(3).sum(), 3.0)", "pass"),
    }
    bad = 0
    for name, (src, want) in probes.items():
        r = run(program("", src, ""), timeout_s=5)
        ok = (r["status"] == want) if want else (r["status"] != "pass")
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'} {name:12s} got={r['status']:8s} kind={r['kind']}")
    print("isolation:", isolation(), "| numpy:", SITE)
    return int(bad > 0)


if __name__ == "__main__":
    if sys.argv[1:] == ["selftest"]:
        raise SystemExit(selftest())
