"""Thin GPTAQ solve + canonical-bias export adapter for comparison 068."""
import argparse
import copy
import hashlib
import json
import math
import sys
import time
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
for sub in ("", "gptaq-comparison068001", "refs", "j2-solve001",
            "j2-calibration001", "j2-export001"):
    p = str(CODE / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

import bias_export_001 as b
import j2_solve
import judge_baseline_001 as jb
import judge_int4_001 as q

ARMS = ("WIKI_REPLAY", "JUDGE_MIX")
ALPHA = 0.25
DEVICE = "cpu"
RUN_ID = "gptaq-comparison068-001"
BIAS_NAMES = 108
N_ROWS = 128
SEQ_LEN = 2048


def _sha(path):
    return jb.sha256_file(path)


def _load(path):
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


def _new_outputs(out_dir, scratch_dir):
    out, scratch = Path(out_dir), Path(scratch_dir)
    if out.exists() or scratch.exists():
        raise FileExistsError("artifact output and scratch must be fresh/exclusive")
    if out.resolve() == scratch.resolve():
        raise ValueError("artifact output and scratch must be disjoint")
    return out, scratch


def build_gptaq_kwargs(api, scratch, gptaq_cls=None, base_builder=None):
    """Clone the accepted GPTQ recipe and change only gptaq None -> CPU GPTAQ."""
    if gptaq_cls is None:
        from gptqmodel.quantization.config import GPTAQConfig as gptaq_cls
    builder = base_builder or q.build_gptq_kwargs
    kwargs = builder(api, scratch)
    kwargs["gptaq"] = gptaq_cls(alpha=ALPHA, device=DEVICE)
    return kwargs


class GPTAQBackend(j2_solve.QSolveBackend):
    """Subclass with a bounded kwargs injection and explicit restoration."""

    def __init__(self, inputs, arm, gptaq_cls=None):
        super().__init__(inputs, arm)
        self.gptaq_cls = gptaq_cls

    def freeze(self, ctx, out, scratch, progress=None):
        original = q.build_gptq_kwargs
        q.build_gptq_kwargs = lambda api, scratch: build_gptaq_kwargs(
            api, scratch, gptaq_cls=self.gptaq_cls, base_builder=original)
        try:
            state = super().freeze(ctx, out, scratch, progress)
        finally:
            q.build_gptq_kwargs = original
        if q.build_gptq_kwargs is not original:
            raise AssertionError("q.build_gptq_kwargs was not restored")
        freeze = copy.deepcopy(state["freeze"])
        freeze["run_id"] = RUN_ID
        freeze["kind"] = "gptaq_quantize_freeze"
        freeze["gptaq"] = {"alpha": ALPHA, "device": DEVICE,
                           "class": "GPTAQConfig",
                           "injection": "bounded q.build_gptq_kwargs override, restored"}
        freeze["adapter_sha256"] = _sha(__file__)
        freeze["recipe"] = "accepted GPTQ recipe with only gptaq enabled"
        state["freeze"] = freeze
        return state


def validate_shared_calibration(calibration):
    """Validate the actual copied rows, order and all-one masks."""
    rows = calibration.rows
    if not isinstance(rows, list) or len(rows) != N_ROWS:
        raise ValueError("calibration must contain exactly128 rows")
    hashes = []
    for index, row in enumerate(rows):
        ids = row.get("input_ids") if isinstance(row, dict) else None
        mask = row.get("attention_mask") if isinstance(row, dict) else None
        if not isinstance(ids, list) or len(ids) != SEQ_LEN:
            raise ValueError(f"calibration row {index} is not 2048 token IDs")
        if mask != [1] * SEQ_LEN:
            raise ValueError(f"calibration row {index} mask is not all ones")
        hashes.append(jb.token_hash(ids))
    prov = calibration.provenance
    if prov.get("rows") != N_ROWS or prov.get("seq_len") != SEQ_LEN:
        raise ValueError("calibration provenance row/sequence shape differs")
    if prov.get("row_token_hashes") != hashes:
        raise ValueError("calibration row order/hashes differ from provenance")
    if prov.get("rows_digest") != q.rows_digest(hashes):
        raise ValueError("calibration rows digest differs")
    return {"rows": N_ROWS, "seq_len": SEQ_LEN, "attended_tokens": N_ROWS * SEQ_LEN,
            "row_token_hashes": hashes,
            "rows_sha256": hashlib.sha256(
                json.dumps(hashes, separators=(",", ":")).encode()).hexdigest(),
            "all_one_masks": True,
            "plan_file_sha256": prov["plan_file_sha256"],
            "canonical_sha256": prov["canonical_sha256"]}


def _as_list(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


@contextmanager
def validate_prepare_dataset(expected_rows, base_cls=None):
    """Inspect actual prepare_dataset return rows; no extra call or forward."""
    if base_cls is None:
        from gptqmodel.models.base import BaseQModel as base_cls
    original = base_cls.prepare_dataset
    calls = []

    def wrapped(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        actual_ids, actual_masks = [], []
        for batch in result:
            ids = _as_list(batch["input_ids"])
            mask = _as_list(batch["attention_mask"])
            if ids and isinstance(ids[0], list):
                actual_ids.extend(ids)
            else:
                actual_ids.append(ids)
            if mask and isinstance(mask[0], list):
                actual_masks.extend(mask)
            else:
                actual_masks.append(mask)
        expected_ids = [row["input_ids"] for row in expected_rows]
        expected_masks = [row["attention_mask"] for row in expected_rows]
        if actual_ids != expected_ids or actual_masks != expected_masks:
            raise ValueError("prepare_dataset changed calibration row order/masks")
        calls.append({
            "rows": len(actual_ids),
            "seq_len": len(actual_ids[0]) if actual_ids else 0,
            "all_one_masks": all(mask == [1] * SEQ_LEN for mask in actual_masks),
            "rows_sha256": hashlib.sha256(json.dumps(
                actual_ids, separators=(",", ":")).encode()).hexdigest(),
        })
        return result

    base_cls.prepare_dataset = wrapped
    try:
        yield calls
    finally:
        base_cls.prepare_dataset = original


def source_embedding_from_raw(raw):
    tie = raw.get("tie_proof") or {}
    value = tie.get("source_embedding_sha256")
    if not isinstance(value, str) or len(value) != 64 or any(
            c not in "0123456789abcdef" for c in value):
        raise ValueError("raw tie proof lacks the source embedding hash")
    if raw.get("saved_embedding_matches_source") is not True:
        raise ValueError("raw solve did not prove saved embedding == source")
    return value


@contextmanager
def count_processor_hooks():
    """Count actual GPTQ/NativeProcessor hook calls and token rows; no new forward."""
    from gptqmodel.looper.gptq_processor import GPTQProcessor
    from gptqmodel.looper.native_processor import NativeProcessor
    records = {
        "GPTQProcessor": {"hook_calls": 0, "input_rows": 0, "shapes": []},
        "NativeProcessor": {"hook_calls": 0, "input_rows": 0, "shapes": []},
    }
    originals = []

    def wrap(cls, label):
        original = cls.pre_process_fwd_hook
        originals.append((cls, original))

        def factory(self, name):
            hook = original(self, name)

            def counted(module, inp, out):
                record = records[label]
                record["hook_calls"] += 1
                if inp and hasattr(inp[0], "shape"):
                    shape = [int(v) for v in inp[0].shape]
                    record["shapes"].append(shape)
                    if len(shape) >= 2:
                        record["input_rows"] += math.prod(shape[:-1])
                return hook(module, inp, out)
            return counted
        cls.pre_process_fwd_hook = factory

    wrap(GPTQProcessor, "GPTQProcessor")
    wrap(NativeProcessor, "NativeProcessor")
    try:
        yield records
    finally:
        for cls, original in originals:
            cls.pre_process_fwd_hook = original


def run_artifact(inputs, arm, out_dir, scratch_dir, backend=None):
    if arm not in ARMS:
        raise ValueError(f"unsupported GPTAQ arm {arm!r}")
    backend = backend or GPTAQBackend(inputs, arm)
    ctx = backend.prepare()
    calibration = validate_shared_calibration(ctx["calibration"])
    out, scratch = _new_outputs(out_dir, scratch_dir)
    out.mkdir()
    scratch.mkdir()
    record = {"run_id": RUN_ID, "kind": "gptaq_artifact",
              "arm": arm, "parent_identity": "original",
              "completed": False, "accepted_for_native": False,
              "quality_accepted": False, "native_pending": True,
              "gptaq": {"alpha": ALPHA, "device": DEVICE},
              "adapter_sha256": _sha(__file__),
              "started_unix": time.time()}
    progress = {"stage": "prepared"}
    try:
        state = backend.freeze(ctx, out, scratch, progress)
        jb.write_new_json(out / "gptaq_freeze.json", state["freeze"])
        record["freeze_sha256"] = _sha(out / "gptaq_freeze.json")
        with validate_prepare_dataset(ctx["calibration"].rows) as prepare_calls:
            with count_processor_hooks() as counts:
                raw = backend.solve(ctx, state, out, scratch, progress)
        if not prepare_calls:
            raise ValueError("actual prepare_dataset was not observed")
        if counts["NativeProcessor"]["hook_calls"] <= 0:
            raise ValueError("actual NativeProcessor hook was not observed")
        source_embedding = source_embedding_from_raw(raw)
        raw = copy.deepcopy(raw)
        raw["run_id"] = RUN_ID
        raw["kind"] = "gptaq_raw_solve"
        raw["gptaq"] = {"alpha": ALPHA, "device": DEVICE}
        raw["processor_hook_counts"] = counts
        raw["prepare_dataset_calls"] = prepare_calls
        raw["calibration_rows"] = calibration
        jb.write_new_json(out / "gptaq_raw.json", raw)
        record["raw_sha256"] = _sha(out / "gptaq_raw.json")
        post = backend.rehash(ctx)
        if post.get("source_unchanged") is not True or \
                post.get("config_sha256") != inputs["expected"]["proposed_config_sha256"]:
            raise ValueError("source/config changed after solve")
        shapes = b.bias_shapes(state["cfg_json"],
                               n_layers=state["cfg_json"]["num_hidden_layers"])
        proof = b.derive_checkpoint(out / "w4_model", ctx["resolved_dir"],
                                    out / "canonical_model", shapes)
        proof_path = out / "gptaq_bias_proof.json"
        jb.write_new_json(proof_path, proof)
        canonical = out / "canonical_model"
        files = b.file_manifest(canonical)
        qcfg = _load(canonical / "quantize_config.json")
        saved_config = q.check_saved_config(qcfg, ctx["proposed"]["export_config"])
        headers, total = q.saved_headers(canonical)
        inventory = q.check_inventory(
            headers, state["cfg_json"], q.saved_stats_fn(canonical, headers))
        embedding = q.saved_tensor_sha(canonical, headers, q.EMB_NAME)
        replacements = proof.get("replacements")
        if not isinstance(replacements, list) or len(replacements) != BIAS_NAMES:
            raise ValueError("canonical proof does not contain exactly108 biases")
        if {r["name"] for r in replacements} != set(shapes):
            raise ValueError("canonical proof bias name set differs")
        if any(r["source"]["dtype"] != "torch.bfloat16" or
               r["source"]["shape"] != shapes[r["name"]] for r in replacements):
            raise ValueError("canonical proof bias dtype/shape differs")
        record.update({
            "source": ctx["source"], "source_dir": str(ctx["resolved_dir"]),
            "source_files_sha256": ctx["source"]["file_sha256"],
            "proposed_config_sha256": inputs["expected"]["proposed_config_sha256"],
            "calibration_plan_sha256": inputs["expected"]["calibration_plan_sha256"],
            "calibration_provenance_sha256": ctx["calibration"].provenance_sha256,
            "calibration_rows": calibration,
            "effective_config": state["freeze"]["effective_config"],
            "quantize_seconds": raw.get("quantize_seconds"),
            "peak_gpu_allocated_bytes": raw.get("peak_gpu_allocated_bytes"),
            "peak_gpu_reserved_bytes": raw.get("peak_gpu_reserved_bytes"),
            "peak_rss_bytes": raw.get("peak_rss_bytes"),
            "processor_hook_counts": counts,
            "prepare_dataset_calls": prepare_calls,
            "source_embedding_sha256": source_embedding,
            "source_rehash_after": post["source"],
            "source_unchanged_after": post["source_unchanged"],
            "config_sha256_after": post["config_sha256"],
            "canonical_model_dir": str(canonical.resolve()),
            "canonical_files": files,
            "canonical_safetensors_bytes": total,
            "canonical_saved_config": saved_config,
            "canonical_inventory": inventory,
            "canonical_embedding_sha256": embedding,
            "canonical_embedding_matches_source": embedding == source_embedding,
            "bias_proof": {"path": str(proof_path.resolve()),
                           "sha256": _sha(proof_path)},
            "bias_names": sorted(shapes),
            "nonbias_payloads_unchanged": True,
            "completed": True,
        })
        if record["canonical_embedding_matches_source"] is not True:
            raise ValueError("canonical embedding does not match source")
        jb.write_new_json(out / "gptaq_artifact.json", record)
        return record
    except BaseException as exc:
        record["error"] = repr(exc)
        record["progress"] = progress
        record["finished_unix"] = time.time()
        try:
            jb.write_new_json(out / "gptaq_error.json", record)
        except BaseException:
            pass
        raise


def main(argv=None):
    p = argparse.ArgumentParser(description="Build one GPTAQ artifact and canonical bias export")
    p.add_argument("--inputs", required=True)
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--out", required=True)
    p.add_argument("--scratch", required=True)
    a = p.parse_args(argv)
    print(json.dumps(run_artifact(_load(a.inputs), a.arm, a.out, a.scratch),
                     sort_keys=True))


if __name__ == "__main__":
    main()
