"""Sequential three-arm CHECK055 batch operator (stdlib-collision-free name).

Drives one real runner CLI child process per arm in fixed order, stops at the
first failure, and compares the actual receipt observations.  No retry,
resume, or pooling.  The superseded operator.py is preserved unused.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import runner

ARMS = ("bf16", "WIKI_REPLAY", "JUDGE_MIX")
W4_PREFIX = "w4_"


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _strip_w4(observed):
    """Common observed projection: drop only w4_* precision extras."""
    if not isinstance(observed, dict):
        raise ValueError("receipt observed profile is missing")
    return {k: v for k, v in observed.items() if not k.startswith(W4_PREFIX)}


def _common(packet, receipt):
    """Arm-independent frozen identity + ACTUAL receipt observations.

    Excludes the arm field by construction; requires the actual receipt
    generation_config (nonempty) and the actual common observed profile.
    """
    if not isinstance(receipt, dict):
        raise ValueError("receipt is missing")
    generation_config = receipt.get("generation_config")
    observed = receipt.get("observed_profile")
    tokenizer_files = receipt.get("tokenizer_files")
    if not isinstance(generation_config, dict) or not generation_config:
        raise ValueError(f"receipt lacks actual generation_config: {packet['arm']}")
    if not isinstance(tokenizer_files, dict) or not tokenizer_files:
        raise ValueError(f"receipt lacks actual tokenizer file map: {packet['arm']}")
    return {
        "requests_sha256": packet["requests"]["sha256"],
        "source_root": str(Path(packet["source_root"]).resolve()),
        "source_files_sha256": packet["source_files_sha256"],
        "profile_spec_sha256": packet["profile_spec"]["sha256"],
        "source_embedding_sha256": packet["source_embedding_sha256"],
        "seed": packet["seed"],
        "max_context": packet["max_context"],
        "primary_count": packet["primary_count"],
        "repeat_count": packet["repeat_count"],
        "generation_config": generation_config,
        "tokenizer_files": tokenizer_files,
        "observed_common": _strip_w4(observed),
    }


def run_batch(packet_paths, runner_path, out_root, child=None):
    if len(packet_paths) != 3:
        raise ValueError("batch operator requires exactly three packets")
    out = Path(out_root)
    out.mkdir(parents=True, exist_ok=False)
    packets, hashes = [], []
    for arm, p in zip(ARMS, packet_paths):
        p = Path(p)
        doc = _load(p)
        if doc.get("arm") != arm:
            raise ValueError("batch operator packet arm order differs")
        runner.validate_packet(doc)
        packets.append(doc)
        hashes.append(_sha(p))
    results = []
    try:
        for index, (arm, packet, packet_sha) in enumerate(
                zip(ARMS, packets, hashes)):
            run_out = out / f"run-{arm}"
            cmd = [sys.executable, str(Path(runner_path)), "--packet",
                   str(packet_paths[index]), "--packet-sha", packet_sha,
                   "--out", str(run_out)]
            if child is None:
                proc = subprocess.run(cmd, cwd=str(Path(runner_path).parent),
                                      capture_output=True, text=True)
                rc = proc.returncode
                stderr = proc.stderr[-4000:]
            else:
                rc = child(cmd, str(Path(runner_path).parent))
                stderr = ""
            if rc != 0:
                (out / "operator-error.json").write_text(json.dumps({
                    "arm": arm, "returncode": rc, "stderr": stderr,
                    "no_retry": True}, sort_keys=True))
                raise RuntimeError(f"runner child failed for {arm}")
            receipt = _load(run_out / "process-receipt.json")
            if receipt.get("arm") != arm or \
                    receipt.get("packet_sha256") != packet_sha:
                raise ValueError(f"receipt identity differs: {arm}")
            counts = receipt.get("counts") or {}
            if counts.get("primary") != 1800 or counts.get("repeat") != 16:
                raise ValueError(f"receipt counts differ: {arm}")
            results.append((packet, receipt))
        common = [_common(p, r) for p, r in results]
        for row in common[1:]:
            if row != common[0]:
                raise ValueError(
                    "arms differ in frozen request/source/observed identity")
        final = {
            "arms": list(ARMS),
            "results": [
                {"arm": p["arm"],
                 "packet_sha256": _sha(Path(pp)),
                 "receipt": str(out / f"run-{p['arm']}" /
                                 "process-receipt.json")}
                for p, pp in zip(packets, packet_paths)],
            "common": common[0], "no_retry": True, "complete": True,
        }
        (out / "operator-result.json").write_text(
            json.dumps(final, sort_keys=True))
        return final
    except BaseException as exc:
        (out / "operator-error.json").write_text(json.dumps({
            "error": repr(exc),
            "completed_arms": [r[0]["arm"] for r in results],
            "no_retry": True}, sort_keys=True))
        raise


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--packet", action="append", required=True,
                   help="packet path; give exactly three, in arm order")
    p.add_argument("--runner", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    print(json.dumps(run_batch(a.packet, a.runner, a.out), sort_keys=True))


if __name__ == "__main__":
    main()
