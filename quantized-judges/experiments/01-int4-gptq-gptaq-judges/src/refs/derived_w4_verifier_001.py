"""Fresh CPU verification seam for explicit source-exact BF16 bias derived acceptance.
No model load, GPU, acceptance writes or ordinary-success record fabrication.
"""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

BIAS_SHA = "6f4aa673372b3b4ecda8611f805a4c54d49f489a69c4ca4f5af6a71c5c63de39"
HELPER_SHA = "2b5e2d8e26313ccdedd866a994b0a51d7ad163c60cb4877c1e24de94d2d8c93d"
KIND = "gptq_bf16_bias_export_acceptance"
POLICY = {"kind": KIND, "version": 3, "serializer_sha256": BIAS_SHA, "helper_sha256": HELPER_SHA,
          "path_policy": "POSIX uid0 direct /home <-> /fs/atipa/home only; trusted real infrastructure; all descendant symlinks forbidden",
          "bias_observer": {"id": "marlin-single32-inverse-observed-canonical-bf16-exact-no-padding-v1", "observer_sha256": BIAS_SHA,
                            "permutation": [2 * i + j for i in range(4) for j in (0, 1, 8, 9, 16, 17, 24, 25)],
                            "implementation_source_sha256": {"nn_modules/qlinear/marlin.py": "058f409325213e0839e33480b81bb46ffd6d52bafbe2fa919508d27f0c2513c3",
                                                              "utils/marlin.py": "a63219ac1f3c557d0974200aa3341789c3424a61c4da3232229b095fe0ab8c8d"}},
          "correction": "exact own-source BF16 replacement of108 QKV attention biases; all other tensor bytes unchanged"}
ARMS = {"original_w4": "original", "candidate2_w4": "candidate2", "control_w4": "control"}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for data in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def sha_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def require_ref_file(item):
    if not isinstance(item, dict) or set(item) != {"path", "sha256"} or not isinstance(item["sha256"], str) or len(item["sha256"]) != 64:
        raise AssertionError("explicit proof path AND64-character expected SHA256 required")
    path = Path(item["path"])
    if path.is_symlink() or not path.is_file() or sha(path) != item["sha256"]:
        raise AssertionError("stale/missing referenced proof hash")
    return path


def read_ref(item):
    return json.loads(require_ref_file(item).read_text(encoding="utf-8"))


def read_reference(path, expected):
    ref = read_ref({"path": str(path), "sha256": expected})
    if ref.get("kind") != "derived_w4_reference" or ref.get("arm") not in ARMS or not isinstance(ref.get("model_dir"), str):
        raise AssertionError("not an explicit derived-W4 arm reference")
    for key in ("acceptance", "export", "tensor", "native", "inputs"):
        read_ref(ref.get(key))
    inputs = read_ref(ref["inputs"])
    for item in list(inputs.get("files", {}).values()) + list(inputs.get("audits", {}).values()):
        require_ref_file(item)
    if ref.get("staging") is not None:
        for name in ("amendment", "copy_proof", "old_inputs", "new_inputs"):
            read_ref(ref["staging"].get(name))
    return ref


def verify_staging(ref, export, inputs):
    historical = export["parent_facts"]["freeze"]["source"]["dir"]
    staged = inputs["source_args"]["model_dir"]
    staging = ref.get("staging")
    if Path(historical).resolve() == Path(staged).resolve() and staging is None:
        return None
    if not isinstance(staging, dict) or set(staging) != {"amendment", "copy_proof", "old_inputs", "new_inputs"}:
        raise AssertionError("content-identical staging requires BOTH receipts and explicit old/new input references")
    amendment, copied, old, new = (read_ref(staging[k]) for k in ("amendment", "copy_proof", "old_inputs", "new_inputs"))
    delta_old, delta_new = copy.deepcopy(old), copy.deepcopy(new)
    old_source = delta_old["source_args"].pop("model_dir")
    new_source = delta_new["source_args"].pop("model_dir")
    if delta_old != delta_new or new != inputs or staging["new_inputs"] != ref["inputs"]:
        raise AssertionError("staging changed more than source_args.model_dir")
    if (Path(old_source).resolve(), Path(new_source).resolve()) != (Path(historical).resolve(), Path(staged).resolve()):
        raise AssertionError("staging old/new source paths do not join historical/current source")
    expected = {"old_inputs_sha256": staging["old_inputs"]["sha256"], "new_inputs_sha256": staging["new_inputs"]["sha256"],
                "sole_semantic_change": "source_args.model_dir", "old_source": old_source, "new_source": new_source, "source_byte_changes": 0}
    if any(amendment.get(k) != v for k, v in expected.items()):
        raise AssertionError("source staging amendment does not bind exact path-only change")
    files = export["parent_facts"]["freeze"]["source"]["file_sha256"]
    if copied.get("status") != "PASS" or copied.get("original_unchanged") is not True or copied.get("source") != old_source or copied.get("target") != new_source or copied.get("files_sha256") != files:
        raise AssertionError("source copy receipt does not bind exact unchanged files")
    for name, digest in files.items():
        if Path(name).name != name:
            raise AssertionError("unsafe source filename")
        for directory in (old_source, new_source):
            if sha(Path(directory) / name) != digest:
                raise AssertionError("source staging original/current content changed")
    return staging


def expected_acceptance(export, inputs, native, reference):
    facts = export["parent_facts"]
    return {"run_id": "bias-derived-export-001", "kind": KIND, "accepted": True, "status": "DERIVED_EXPORT_ACCEPTED", "script_sha256": BIAS_SHA,
            "export_proof_sha256": reference["export"]["sha256"], "native_proof_sha256": reference["native"]["sha256"],
            "description": "classical GPTQ with source-exact BF16 bias export correction", "arm": ARMS[reference["arm"]], "helper_sha256": HELPER_SHA,
            "inputs_sha256": reference["inputs"]["sha256"], "raw_parent": {"original_completed": False, "files": inputs["files"], "raw_files": facts["raw_files"]},
            "derived_files": export["derived_files"], "source": facts["source"], "config": facts["freeze"]["effective_config"],
            "calibration": {k: facts["freeze"][k] for k in ("calibration_provenance_sha256", "calibration_rows_sha256", "calibration_rows_file_sha256")},
            "quantization_runtime": facts["freeze"]["runtime"], "quantization_precision": facts["record"]["loaded"],
            "original_solve_cost": {k: facts["record"].get(k) for k in ("quantize_seconds", "peak_gpu_allocated_bytes", "peak_gpu_reserved_bytes", "peak_rss_bytes")},
            "deterministic_export_cost": {k: export.get(k) for k in ("export_seconds", "peak_rss_bytes")},
            "native_cost": {k: native.get(k) for k in ("load_seconds", "native_seconds", "peak_gpu_allocated_bytes", "peak_gpu_reserved_bytes", "peak_rss_bytes")},
            "inventory": export["inventory"], "storage": export["storage"], "native_runtime": native["runtime"], "native_identity": native["native_identity"],
            "bias_layout_policy": native["bias_layout_policy"],
            "source_embedding_sha256": facts["record"]["tie_proof"]["source_embedding_sha256"]}


def check_acceptance_join(acceptance, export, inputs, native, reference):
    wanted = expected_acceptance(export, inputs, native, reference)
    if set(acceptance) != set(wanted) | {"created_unix", "finished_unix"} or any(acceptance.get(k) != value for k, value in wanted.items()):
        raise AssertionError("acceptance does not exactly join actual parent/export/native/source facts")
    times = [acceptance[k] for k in ("created_unix", "finished_unix")]
    if any(type(t) not in (int, float) or not math.isfinite(t) for t in times) or times[1] < times[0]:
        raise AssertionError("acceptance completion timing malformed")
    if export["parent_facts"]["record"].get("completed") is not False or export.get("accepted") is not False or native.get("accepted") is not False:
        raise AssertionError("failed parent/export/native states must not be relabeled accepted")


def recheck_native_files(b, native, inputs):
    for path, digest in native["native_identity"]["loaded_binary_sha256"].items():
        b.require_hash(path, digest)
    for name, digest in native["native_identity"]["source_sha256"].items():
        b.require_hash(Path(inputs["package_root"]) / name, digest)
    for item in native["tie_api_sources"].values():
        b.require_hash(item["path"], item["sha256"])


def verify(path, expected):
    ref = read_reference(path, expected)
    companion = Path(__file__).resolve().parent / "bias_export_001.py"
    if sha(companion) != BIAS_SHA:
        raise AssertionError("approved bias verifier/observer source hash changed")
    import bias_export_001 as b
    if Path(b.__file__).resolve() != companion:
        raise AssertionError("different bias companion already imported")
    export_path = Path(ref["export"]["path"])
    root = export_path.parent
    if export_path.name != "export_proof.json" or Path(ref["tensor"]["path"]).resolve() != (root / "tensor_proof.json").resolve() or Path(ref["model_dir"]).resolve() != (root / "model").resolve():
        raise AssertionError("model/tensor path is not the derived artifact (raw parent is ineligible)")
    export, inputs, q, tensors = b.verify_export(root, ref["export"]["sha256"])
    if ref["inputs"]["sha256"] != export["inputs_sha256"] or Path(ref["inputs"]["path"]).resolve() != Path(export["inputs_path"]).resolve() or ref["tensor"]["sha256"] != export["tensor_proof_sha256"]:
        raise AssertionError("explicit input/tensor reference does not join export proof")
    native, acceptance = read_ref(ref["native"]), read_ref(ref["acceptance"])
    if export["arm"] != ARMS[ref["arm"]] or inputs["arm"] != ARMS[ref["arm"]]:
        raise AssertionError("requested W4 arm differs from own parent export")
    b.native_gate(q, native, export, tensors, ref["export"]["sha256"], require_completed=True)
    if b.bias_layout_policy() != POLICY["bias_observer"] or native.get("bias_layout_policy") != POLICY["bias_observer"]:
        raise AssertionError("native proof does not use the exact new canonical observer policy")
    check_acceptance_join(acceptance, export, inputs, native, ref)
    recheck_native_files(b, native, inputs)
    staging = verify_staging(ref, export, inputs)
    # Rehash the explicit reference and every input edge after the expensive exhaustive verifier.
    if read_reference(path, expected) != ref:
        raise AssertionError("reference manifest changed during verification")
    b.load_inputs(export["inputs_path"], export["inputs_sha256"])
    source_hashes = export["parent_facts"]["source"]["file_sha256"]
    addendum = read_ref(inputs["audits"]["addendum"])
    package_sources = {name: item["sha256"] for name, item in addendum["actual_hpc_package_sources"].items()}
    payload = {"kind": "verified_derived_w4_payload", "complete": True, "reference_sha256": expected, "verifier_sha256": sha(__file__), "policy": POLICY,
               "arm": ref["arm"], "model_dir": str((root / "model").resolve()), "references": ref, "source_file_sha256": source_hashes,
               "source_file_map_sha256": sha_json(source_hashes), "derived_files": export["derived_files"], "derived_file_map_sha256": sha_json(export["derived_files"]),
               "acceptance": acceptance, "freeze": export["parent_facts"]["freeze"], "raw_record": export["parent_facts"]["record"],
               "inventory": export["inventory"], "storage": export["storage"], "native_identity": native["native_identity"], "native_tie_api_sources": native["tie_api_sources"],
               "quantization_package_sources": package_sources,
               "native_bias_layout_policy": native["bias_layout_policy"],
               "bias_replacements": [{"name": row["name"], "source": row["source"]} for row in tensors["replacements"]], "staging": staging}
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reference", required=True)
    parser.add_argument("--expect-reference-sha256", required=True)
    args = parser.parse_args(argv)
    result = verify(args.reference, args.expect_reference_sha256)
    print(json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
