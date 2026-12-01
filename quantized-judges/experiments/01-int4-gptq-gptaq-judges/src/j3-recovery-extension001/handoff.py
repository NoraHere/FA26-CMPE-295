"""Bounded dead-writer terminal-proof verifier for recovery handoff.

Trust boundary: the caller supplies the RAW local supervisor wait record or
raw terminal scheduler record; this verifier hashes and parses it and matches
it to the sealed old claim. A bare JSON assertion, PID absence, or timeout is
not sufficient. HPC callers must also have root provenance for the raw record.
"""
import hashlib
import json
import os
import re
import secrets
from datetime import datetime, timedelta

LOCAL_SCHEMA = "j3-local-supervisor-wait-v1"
HPC_SCHEMA = "j3-hpc-terminal-accounting-v1"
LOCAL_KEYS = {"schema", "job_id", "host", "pid", "start_identity", "boot_id",
              "supervisor_pid", "wait_status", "exit_code", "signal",
              "terminated", "observed_utc", "stdout_sha256", "stderr_sha256"}
HPC_HEADER = "JobID|User|State|ExitCode|ElapsedRaw|AllocTRES|NodeList"
HPC_PROVENANCE_KEYS = {"schema", "job_id", "host", "raw_sha256",
                       "captured_by", "observed_utc"}
_CAPTURES = {}


def _canonical(v):
    return json.dumps(v, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _hex(v):
    return isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)


def _utc(v):
    try:
        stamp = datetime.fromisoformat(v)
    except (TypeError, ValueError) as exc:
        raise ValueError("terminal observed_utc invalid") from exc
    if stamp.tzinfo is None or stamp.utcoffset() != timedelta(0):
        raise ValueError("terminal observed_utc must be UTC")
    return stamp


def parse_local_record(raw):
    try:
        record = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("raw supervisor wait is not JSON") from exc
    if not isinstance(record, dict) or set(record) != LOCAL_KEYS:
        raise ValueError("raw supervisor wait fields differ")
    if record["schema"] != LOCAL_SCHEMA or record["terminated"] is not True:
        raise ValueError("old writer is not proven terminal")
    if record["wait_status"] not in ("exited", "signaled"):
        raise ValueError("wait status is ambiguous")
    if record["exit_code"] is not None and type(record["exit_code"]) is not int:
        raise ValueError("exit code invalid")
    if record["signal"] is not None and type(record["signal"]) is not int:
        raise ValueError("signal invalid")
    if record["wait_status"] == "exited" and (record["exit_code"] is None or record["signal"] is not None):
        raise ValueError("exited wait lacks clean exit code")
    if record["wait_status"] == "signaled" and (record["signal"] is None or record["exit_code"] is not None):
        raise ValueError("signaled wait lacks signal")
    _utc(record["observed_utc"])
    if type(record["supervisor_pid"]) is not int or record["supervisor_pid"] <= 0:
        raise ValueError("supervisor pid invalid")
    if not record["boot_id"] or not isinstance(record["boot_id"], str):
        raise ValueError("boot id missing")
    for key in ("stdout_sha256", "stderr_sha256"):
        if not _hex(record[key]):
            raise ValueError(f"terminal proof {key} invalid")
    return record


def _proc_identity(pid):
    with open(f"/proc/{pid}/stat", "r", encoding="utf-8") as f:
        fields = f.read().split()
    start_ticks = fields[21]
    with open("/proc/sys/kernel/random/boot_id", "r", encoding="utf-8") as f:
        boot = f.read().strip()
    import socket
    return {"pid": pid, "start_identity": f"start_ticks:{start_ticks}",
            "boot_id": boot, "host": socket.gethostname()}


def capture_local_terminal(pid, expected, observed, stdout_bytes, stderr_bytes,
                           job_id, host, start_identity, boot_id):
    """Actually reap a direct child with os.waitpid; return certified capture.

    The caller must own the child. This is the trusted OS-capture boundary;
    observed boot/start identity must have been read from /proc while alive.
    """
    if type(pid) is not int or pid <= 0:
        raise ValueError("child pid invalid")
    if (observed.get("pid") != pid or observed.get("boot_id") != boot_id
            or observed.get("start_identity") != start_identity
            or observed.get("host") != host or observed.get("job_id") != job_id):
        raise ValueError("observed process identity differs from wait target")
    if (expected.get("pid") != pid or expected.get("host") != host
            or expected.get("job_id") != job_id
            or expected.get("start_identity") != start_identity):
        raise ValueError("capture target differs from sealed old claim")
    actual = _proc_identity(pid)
    if (actual["boot_id"] != boot_id or actual["start_identity"] != start_identity
            or actual["host"] != host):
        raise ValueError("actual /proc identity differs from observed/expected")
    try:
        waited_pid, status = os.waitpid(pid, 0)
    except ChildProcessError as exc:
        raise ValueError("child was already reaped or is not a child") from exc
    if waited_pid != pid:
        raise ValueError("waitpid returned a different child")
    if os.WIFEXITED(status):
        wait_status, exit_code, signal = "exited", os.WEXITSTATUS(status), None
        exit_status = exit_code
    elif os.WIFSIGNALED(status):
        wait_status, exit_code, signal = "signaled", None, os.WTERMSIG(status)
        exit_status = f"SIGNALED:{signal}"
    else:
        raise ValueError("wait status is neither exit nor signal")
    record = {"schema": LOCAL_SCHEMA, "job_id": job_id, "host": host,
              "pid": pid, "start_identity": start_identity, "boot_id": boot_id,
              "supervisor_pid": os.getpid(), "wait_status": wait_status,
              "exit_code": exit_code, "signal": signal, "terminated": True,
              "observed_utc": datetime.now().astimezone().isoformat(),
              "stdout_sha256": hashlib.sha256(stdout_bytes).hexdigest(),
              "stderr_sha256": hashlib.sha256(stderr_bytes).hexdigest()}
    from datetime import timezone
    record["observed_utc"] = datetime.now(timezone.utc).isoformat()
    raw = _canonical(record)
    token = secrets.token_hex(32)
    raw_sha = hashlib.sha256(raw).hexdigest()
    _CAPTURES[token] = {"raw_sha256": raw_sha, "supervisor_pid": os.getpid(),
                        "pid": pid, "job_id": job_id, "host": host,
                        "start_identity": start_identity, "boot_id": boot_id}
    proof = {"job_id": job_id, "host": host, "pid": pid,
             "start_identity": start_identity,
             "terminal_sha256": raw_sha,
             "exit_status": exit_status, "wait_status": wait_status,
             "exit_code": exit_code, "signal": signal,
             "capture_token": token}
    return proof, raw


def verify_local_terminal(raw_wait_path, expected, capture):
    """Certify a new transition only with an in-process minted capture token."""
    with open(raw_wait_path, "rb") as f:
        raw = f.read()
    token = capture.get("capture_token") if isinstance(capture, dict) else None
    authority = _CAPTURES.get(token) if token else None
    if authority is None:
        raise ValueError("no actual os.waitpid capture authority")
    if authority["supervisor_pid"] != os.getpid():
        raise ValueError("capture was not made by the current supervisor")
    if authority["raw_sha256"] != hashlib.sha256(raw).hexdigest():
        raise ValueError("capture does not bind these raw wait bytes")
    record = parse_local_record(raw)
    for key in ("job_id", "host", "pid", "start_identity"):
        if record[key] != expected[key] or record[key] != authority[key]:
            raise ValueError(f"terminal proof {key} differs from sealed old claim")
    if record["supervisor_pid"] != authority["supervisor_pid"]:
        raise ValueError("capture supervisor differs")
    exit_status = record["exit_code"] if record["wait_status"] == "exited" else f"SIGNALED:{record['signal']}"
    return {"job_id": record["job_id"], "host": record["host"],
            "pid": record["pid"], "start_identity": record["start_identity"],
            "terminal_sha256": hashlib.sha256(raw).hexdigest(),
            "exit_status": exit_status, "wait_status": record["wait_status"],
            "exit_code": record["exit_code"], "signal": record["signal"]}


def verify_hpc_terminal(raw_accounting_path, expected, root_provenance_path,
                        externally_pinned_provenance_sha256):
    with open(raw_accounting_path, "rb") as f:
        raw = f.read()
    with open(root_provenance_path, "rb") as f:
        prov_raw = f.read()
    if hashlib.sha256(prov_raw).hexdigest() != externally_pinned_provenance_sha256:
        raise ValueError("provenance does not match external trusted pin")
    try:
        text = raw.decode("utf-8")
        prov = json.loads(prov_raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("raw sacct/provenance encoding invalid") from exc
    lines = text.splitlines()
    if not lines or lines[0].strip() != HPC_HEADER or len(lines) != 2:
        raise ValueError("sacct header/row cardinality differs")
    fields = lines[1].split("|")
    if len(fields) != 7:
        raise ValueError("sacct row fields differ")
    job, user, state, exitcode, elapsed, tres, node = fields
    if "." in job or job != expected["job_id"]:
        raise ValueError("sacct is not the exact primary job")
    if node != expected["host"]:
        raise ValueError("sacct NodeList differs from sealed old host")
    if state not in ("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL"):
        raise ValueError("sacct state is not terminal")
    m = re.fullmatch(r"(\d+):(\d+)", exitcode)
    if not m:
        raise ValueError("sacct ExitCode invalid")
    exit_code, signal = int(m.group(1)), int(m.group(2))
    if not elapsed.isdigit() or int(elapsed) < 0:
        raise ValueError("sacct elapsed invalid")
    if not isinstance(prov, dict) or set(prov) != HPC_PROVENANCE_KEYS:
        raise ValueError("root provenance fields differ")
    if (prov["schema"] != "j3-hpc-root-provenance-v1"
            or prov["job_id"] != expected["job_id"] or prov["host"] != expected["host"]
            or prov["raw_sha256"] != hashlib.sha256(raw).hexdigest()):
        raise ValueError("root provenance does not join raw accounting/old job")
    _utc(prov["observed_utc"])
    return {"job_id": job, "host": node, "pid": expected["pid"],
            "start_identity": expected["start_identity"],
            "terminal_sha256": hashlib.sha256(raw).hexdigest(),
            "exit_status": state, "exit_code": exit_code,
            "signal": signal, "elapsed_raw": int(elapsed)}
