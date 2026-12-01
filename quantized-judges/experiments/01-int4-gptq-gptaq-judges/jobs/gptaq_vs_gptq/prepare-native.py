"""Root binds completed own-artifact receipts to fixed native evaluation inputs."""
import hashlib
import json
from pathlib import Path

base = Path(__file__).resolve().parents[1]
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
load = lambda p: json.loads(p.read_text())
ref = lambda p: {"path": str(p), "sha256": sha(p)}
plan = load(base / "native-plan.json")
for name, want in plan["files_sha256"].items():
    assert sha(base / name) == want, name
assert sha(base / "construction-plan.json") == plan["construction_plan_sha256"]
assert sha(base / "inputs/requests.json") == "b1a45e3cbc20c58d0576b8db5018ae1c6bf6aae1c0d8019b18556cf18582036b"
packets = base / "native-packets001"
packets.mkdir(exist_ok=False)
old = Path("/home/SJSU_ID/direct-int4-judge-001/conventional-check055-stage002/packets")
template = load(old / "bf16.json")
code_map = dict(template["source_files_sha256"])
for name in ("gptaq_adapter.py", "gptaq_runner.py"):
    relative = "gptaq-comparison068001/" + name
    code_map[relative] = sha(base / "code" / relative)
for arm in ("bf16", "WIKI_REPLAY", "JUDGE_MIX"):
    packet = load(old / (arm + ".json"))
    packet["requests"] = ref(base / "inputs/requests.json")
    packet["source_root"] = str(base / "code")
    packet["source_files_sha256"] = code_map
    (packets / (arm + ".json")).write_text(json.dumps(packet, indent=2) + "\n")
for arm in ("WIKI_REPLAY", "JUDGE_MIX"):
    root = base / "constructions001" / arm
    record_path = root / "gptaq_artifact.json"
    record = load(record_path)
    assert record["completed"] and record["arm"] == arm
    assert record["run_id"] == "gptaq-comparison068-001"
    assert record["gptaq"] == {"alpha": 0.25, "device": "cpu"}
    assert record["calibration_plan_sha256"] == "268b6d7cbad1579325867cbe0920d53897c92d6de0ce3e28b84c4acbf476b9ae"
    assert record["proposed_config_sha256"] == sha(base / "inputs/proposed-gptaq-config.json")
    assert record["canonical_embedding_matches_source"]
    assert record["nonbias_payloads_unchanged"]
    assert record["processor_hook_counts"]["NativeProcessor"]["hook_calls"] > 0
    assert record["processor_hook_counts"]["GPTQProcessor"]["hook_calls"] > 0
    assert record["prepare_dataset_calls"]
    model = root / "canonical_model"
    for name, fact in record["canonical_files"].items():
        p = model / name
        assert p.stat().st_size == fact["bytes"] and sha(p) == fact["sha256"], name
    proof = record["bias_proof"]
    assert sha(Path(proof["path"])) == proof["sha256"]
    assert len(load(Path(proof["path"]))["replacements"]) == 108
    packet = {"schema": "gptaq-arm-packet-v1", "run_id": "gptaq-comparison068-001",
        "arm": "GPTAQ_" + arm, "requests": ref(base / "inputs/requests.json"),
        "source_root": str(base / "code"), "source_files_sha256": code_map,
        "model_dir": str(model), "model_files": record["canonical_files"],
        "bf16_source_dir": template["bf16_source_dir"],
        "source_embedding_sha256": record["source_embedding_sha256"],
        "profile_spec": ref(base / "inputs/profile-spec.json"),
        "artifact_proof": proof, "artifact_record": ref(record_path),
        "seed": 295, "max_context": 2048, "primary_count": 1800, "repeat_count": 16}
    (packets / ("GPTAQ_" + arm + ".json")).write_text(json.dumps(packet, indent=2) + "\n")
print(json.dumps({"actual_artifacts_bound": 2, "fixed_native_packets": 5,
                  "model_calls": 0, "new_data_selection": 0}))
