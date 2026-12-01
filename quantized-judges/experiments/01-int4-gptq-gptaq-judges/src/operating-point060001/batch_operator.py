"""Fail-fast four-arm operating-point060 batch with parent continuity gate."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import runner

ARMS = ("JUDGE_MIX", "alpha005", "alpha010", "alpha020")
CONTINUITY_KEYS = {"item_id", "token_ids", "decoder_text", "parsed_label",
                   "finish_reason", "stop_reason"}


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _common(packet, receipt):
    generation_config = receipt.get("generation_config")
    observed = receipt.get("observed_profile")
    tokenizer_files = receipt.get("tokenizer_files")
    if not isinstance(generation_config, dict) or not generation_config:
        raise ValueError(f"receipt lacks actual generation_config: {packet['arm']}")
    if not isinstance(observed, dict) or not observed:
        raise ValueError(f"receipt lacks actual observed profile: {packet['arm']}")
    if not isinstance(tokenizer_files, dict) or not tokenizer_files:
        raise ValueError(f"receipt lacks actual tokenizer map: {packet['arm']}")
    return {
        "requests_sha256": packet["requests"]["sha256"],
        "source_root": str(Path(packet["source_root"]).resolve()),
        "source_files_sha256": packet["source_files_sha256"],
        "profile_spec_sha256": packet["profile_spec"]["sha256"],
        "source_embedding_sha256": packet["source_embedding_sha256"],
        "preparation_report_sha256": packet["preparation_report"]["sha256"],
        "parent_model_dir": str(Path(packet["parent_model_dir"]).resolve()),
        "parent_model_files": packet["parent_model_files"],
        "parent_continuity_sha256": packet["parent_continuity"]["sha256"],
        "seed": packet["seed"], "max_context": packet["max_context"],
        "primary_count": packet["primary_count"],
        "repeat_count": packet["repeat_count"],
        "generation_config": generation_config,
        "tokenizer_files": tokenizer_files,
        "observed_profile": observed,
    }


def _continuity(parent_rows, archived):
    if not isinstance(archived, list) or len(archived) != 1200:
        raise ValueError("archived parent continuity is not 1200 rows")
    if len(parent_rows) != 1200:
        raise ValueError("fresh parent primary is not 1200 rows")
    for index, (actual, expected) in enumerate(zip(parent_rows, archived)):
        if not isinstance(expected, dict) or set(expected) != CONTINUITY_KEYS:
            raise ValueError("archived parent row schema differs")
        for key in CONTINUITY_KEYS:
            if actual.get(key) != expected[key]:
                return {"index": index, "item_id": expected.get("item_id"),
                        "field": key, "expected": expected[key],
                        "actual": actual.get(key)}
    return None


def run_batch(packet_paths, runner_path, out_root, child=None):
    if len(packet_paths) != 4:
        raise ValueError("operating-point060 requires exactly four packets")
    packets, hashes = [], []
    for arm, p in zip(ARMS, packet_paths):
        p = Path(p)
        doc = _load(p)
        if doc.get("arm") != arm:
            raise ValueError("operating-point060 packet arm order differs")
        runner.validate_packet(doc)
        packets.append(doc)
        hashes.append(_sha(p))
    out = Path(out_root)
    out.mkdir(parents=True, exist_ok=False)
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
                rc, stderr = proc.returncode, proc.stderr[-4000:]
            else:
                rc, stderr = child(cmd, str(Path(runner_path).parent)), ""
            if rc != 0:
                (out / "operator-error.json").write_text(json.dumps({
                    "arm": arm, "returncode": rc, "stderr": stderr,
                    "completed_arms": [r[0]["arm"] for r in results],
                    "no_retry": True}, sort_keys=True))
                raise RuntimeError(f"runner child failed for {arm}")
            receipt = _load(run_out / "process-receipt.json")
            if receipt.get("arm") != arm or \
                    receipt.get("packet_sha256") != packet_sha:
                raise ValueError(f"receipt identity differs: {arm}")
            counts = receipt.get("counts") or {}
            if counts.get("primary") != 1200 or counts.get("repeat") != 16:
                raise ValueError(f"receipt counts differ: {arm}")
            results.append((packet, receipt))
            if arm == "JUDGE_MIX":
                rows = [json.loads(x) for x in
                        (run_out / "native" / "primary.jsonl").read_text().splitlines()]
                archived = _load(packet["parent_continuity"]["path"])
                mismatch = _continuity(rows, archived)
                if mismatch is not None:
                    (out / "continuity-failure.json").write_text(json.dumps({
                        "kind": "parent_continuity_failure",
                        "fresh_parent_sha256": receipt["packet_sha256"],
                        "archived_reference_sha256": packet["parent_continuity"]["sha256"],
                        "mismatch": mismatch, "candidates_started": False,
                        "no_retry": True}, sort_keys=True))
                    raise RuntimeError("fresh parent does not match archived FIT baseline")
        common = [_common(p, r) for p, r in results]
        for row in common[1:]:
            if row != common[0]:
                raise ValueError("arms differ in frozen common identity")
        final = {
            "arms": list(ARMS),
            "results": [
                {"arm": p["arm"], "packet_sha256": _sha(Path(pp)),
                 "receipt": str(out / f"run-{p['arm']}" /
                                "process-receipt.json")}
                for p, pp in zip(packets, packet_paths)],
            "common": common[0], "parent_continuity_verified": True,
            "candidates_started": True, "no_retry": True, "complete": True,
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
                   help="packet path; give exactly four, in arm order")
    p.add_argument("--runner", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    print(json.dumps(run_batch(a.packet, a.runner, a.out), sort_keys=True))


if __name__ == "__main__":
    main()
