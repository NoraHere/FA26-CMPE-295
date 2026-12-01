"""Root's stdlib-only stage/package identity check; no ML import or forward."""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

base = Path(__file__).resolve().parents[1]
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
plan_path = base / "construction-plan.json"
assert sha(plan_path) == sys.argv[1], "construction plan changed"
plan = json.loads(plan_path.read_text())
assert str(base) == plan["canonical_remote_root"], "stage path differs"
for name, want in plan["files_sha256"].items():
    assert sha(base / name) == want, name
profile = json.loads((base / "inputs/profile-spec.json").read_text())
spec = importlib.util.find_spec("gptqmodel")
assert spec is not None
package = Path(next(iter(spec.submodule_search_locations)))
for name, want in profile["w4_expect"]["w4_package_sources_sha256"].items():
    assert sha(package / name) == want, name
for name, want in json.loads((base / "inputs/expected-native-binaries.json").read_text()).items():
    assert sha(Path(name)) == want, name
print(json.dumps({"stage_identity_pass": True, "files": len(plan["files_sha256"]),
                  "package_and_binary_identity_pass": True, "model_calls": 0}))
