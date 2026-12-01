"""Root executes the five already-fixed native processes; no model implementation."""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

base = Path(__file__).resolve().parents[1]
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(base / "native-plan.json") == sys.argv[1]
plan = json.loads((base / "native-plan.json").read_text())
for name, want in plan["files_sha256"].items():
    assert sha(base / name) == want, name
out = base / "native001"
out.mkdir(exist_ok=False)
results, common = [], None
try:
    for arm in ("bf16", "WIKI_REPLAY", "JUDGE_MIX", "GPTAQ_WIKI_REPLAY", "GPTAQ_JUDGE_MIX"):
        folder = "gptaq-comparison068001" if arm.startswith("GPTAQ_") else "conventional-check055001"
        runner = "gptaq_runner.py" if arm.startswith("GPTAQ_") else "runner.py"
        packet = base / "native-packets001" / (arm + ".json")
        cmd = [sys.executable, "-B", "-u", str(base / "code" / folder / runner),
               "--packet", str(packet), "--packet-sha", sha(packet), "--out", str(out / arm)]
        started = time.monotonic()
        with (base / "logs" / ("native-" + arm + ".stdout")).open("x") as stdout, \
             (base / "logs" / ("native-" + arm + ".stderr")).open("x") as stderr:
            proc = subprocess.run(cmd, stdout=stdout, stderr=stderr)
        results.append({"arm": arm, "returncode": proc.returncode,
                        "elapsed_seconds": time.monotonic() - started, "packet_sha256": sha(packet)})
        assert proc.returncode == 0, "native child failed: " + arm
        receipt = json.loads((out / arm / "process-receipt.json").read_text())
        assert receipt["counts"]["primary"] == 1800 and receipt["counts"]["repeat"] == 16
        identity = {"generation_config": receipt["generation_config"],
                    "tokenizer_files": receipt["tokenizer_files"],
                    "observed_profile": {k: v for k, v in receipt["observed_profile"].items()
                                         if not k.startswith("w4_")}}
        if common is None:
            common = identity
        else:
            assert identity == common, "actual common runtime/decoding changed"
    result = {"complete": True, "results": results, "common": common,
              "primary_expected": 9000, "repeats_expected": 80, "native_plan_sha256": sys.argv[1]}
except BaseException as error:
    result = {"complete": False, "results": results, "error": repr(error),
              "native_plan_sha256": sys.argv[1]}
    (base / "native-execution-receipt.json").write_text(json.dumps(result, indent=2) + "\n")
    raise
(base / "native-execution-receipt.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({"complete": True, "arms": len(results), "primary": 9000, "repeats": 80}))
