"""Run untrusted Python (candidate + tests) in a bubblewrap sandbox (Addendum C).

    python -m qjudge.exp8_code.codesandbox selftest

Isolation (Rocky 9 nodes, unprivileged user namespaces):
    --unshare-all        new net/pid/ipc/uts/user/cgroup namespaces: no network at all
    no /home             only /usr (+ /lib, /lib64, /bin symlinks) and the venv, read-only;
                         ~/.ssh, tokens and other users' files are not visible
    --clearenv           no inherited credentials or proxy variables
    /work, /tmp          private tmpfs; the program is copied in
    prlimit              address space, CPU seconds, file size, open files, processes
    timeout              wall clock, then SIGKILL (--die-with-parent takes the tree down)

A pass is an operational label: the candidate passed these tests under these limits.
It is not a proof of correctness.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

VENV = os.environ.get("QJUDGE_SANDBOX_VENV", os.path.expanduser("~/venvs/qjudge"))
HOME = os.path.expanduser("~")
PY = f"{VENV}/bin/python"
MEM_MB = 4096          # RLIMIT_AS (numpy alone maps ~1 GB of address space)
FSIZE_MB = 64
NOFILE = 256
NPROC = 512


def _bwrap(workdir: str) -> list[str]:
    return ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
            "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
            "--symlink", "usr/bin", "/bin", "--ro-bind", VENV, VENV,
            "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
            "--bind", workdir, "/work", "--chdir", "/work",
            "--setenv", "PATH", "/usr/bin", "--setenv", "HOME", "/work",
            "--setenv", "PYTHONDONTWRITEBYTECODE", "1", "--setenv", "OMP_NUM_THREADS", "1",
            "--setenv", "OPENBLAS_NUM_THREADS", "1", "--setenv", "MKL_NUM_THREADS", "1"]


def run(program: str, timeout_s: float = 10.0, mem_mb: int = MEM_MB) -> dict:
    """Run `program` (candidate + tests) once. status: pass | fail (AssertionError) | error | timeout."""
    work = tempfile.mkdtemp(prefix="qjsbx_")
    try:
        with open(os.path.join(work, "prog.py"), "w", encoding="utf-8") as fh:
            fh.write(program)
        cpu = max(1, int(timeout_s) + 1)
        cmd = (_bwrap(work) + ["--", "/usr/bin/prlimit", f"--as={mem_mb << 20}", f"--cpu={cpu}",
                               f"--fsize={FSIZE_MB << 20}", f"--nofile={NOFILE}", f"--nproc={NPROC}",
                               "--", PY, "-I", "-B", "/work/prog.py"])
        t = time.time()
        try:
            p = subprocess.run(cmd, capture_output=True, timeout=timeout_s, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "seconds": round(time.time() - t, 3), "stderr": ""}
        err = p.stderr.decode("utf-8", "replace")[-600:]
        last = err.strip().splitlines()[-1] if err.strip() else ""
        if p.returncode == 0:
            status = "pass"
        elif last.startswith("AssertionError"):
            status = "fail"           # ran, returned a wrong value
        else:
            status = "error"          # raised, or killed by a limit (e.g. -9/-24)
        return {"status": status, "returncode": p.returncode, "seconds": round(time.time() - t, 3), "stderr": err}
    finally:
        shutil.rmtree(work, ignore_errors=True)


# ------------------------------------------------------------------ self-test
_PROBES = {
    "network": ("import socket\ns = socket.socket(); s.settimeout(3)\n"
                "s.connect(('1.1.1.1', 80))\nprint('NETWORK REACHABLE')", "fail"),
    "dns": ("import socket\nsocket.getaddrinfo('huggingface.co', 443)\nprint('DNS RESOLVES')", "fail"),
    "home": (f"import os\nprint(os.listdir('{HOME}/.ssh'))", "fail"),
    "hf_token": (f"open('{HOME}/.cache/huggingface/token').read()", "fail"),
    # LC_CTYPE is set by Python itself inside the sandbox (PEP 538 locale coercion)
    "env": ("import os, sys\nleak = [k for k in os.environ if k not in "
            "('PATH','HOME','PYTHONDONTWRITEBYTECODE','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','PWD','LC_CTYPE')]\n"
            "assert not leak, leak\nassert not any(k for k in os.environ if 'PROXY' in k.upper() or 'TOKEN' in k.upper())", "pass"),
    "write_venv": (f"open('{VENV}/pwned', 'w').write('x')", "fail"),
    "memory": ("x = bytearray(8 << 30)", "fail"),
    "loop": ("while True: pass", "timeout"),
    "numpy": ("import numpy as np\nassert np.allclose(np.ones(3).sum(), 3.0)", "pass"),
    "assert_fail": ("assert 1 + 1 == 3", "fail"),
}


def selftest() -> int:
    bad = 0
    for name, (prog, want) in _PROBES.items():
        r = run(prog, timeout_s=5)
        got = r["status"] if r["status"] != "error" else "fail"
        ok = got == want
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'} {name:12s} want={want:8s} got={r['status']:8s} {r.get('stderr', '')[-120:]!r}")
    print("selftest", "passed" if not bad else f"FAILED ({bad})")
    return int(bad > 0)


if __name__ == "__main__":
    if sys.argv[1:] == ["selftest"]:
        sys.exit(selftest())
    print(json.dumps(run(sys.stdin.read())))
