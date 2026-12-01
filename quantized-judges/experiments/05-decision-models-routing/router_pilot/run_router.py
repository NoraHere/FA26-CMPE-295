"""Offline, fixed-question Vela inference. Inputs contain no labels or outcomes."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

MODEL_ID = "vllm-sr/Vela-2.0-0.8B"
REVISION = "326b01d81f61fff7fd4ae570e54b87a49119e490"


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def file_digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_inputs(path):
    rows, seen = [], set()
    with Path(path).open(encoding="utf-8-sig") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or set(row) not in ({"id", "group_id", "state"}, {"id", "group_id", "state", "split"}):
                raise ValueError(f"line {lineno}: required keys id,group_id,state and optional split")
            if "split" in row and row["split"] not in ("DEV", "TEST"):
                raise ValueError(f"line {lineno}: split must be DEV or TEST")
            if any(not isinstance(row[k], str) or not row[k].strip() for k in ("id", "group_id")):
                raise ValueError(f"line {lineno}: nonempty string identifiers required")
            if row["id"] in seen:
                raise ValueError(f"line {lineno}: duplicate id")
            if not isinstance(row["state"], (dict, list, str)) or not row["state"]:
                raise ValueError(f"line {lineno}: nonempty state required")
            seen.add(row["id"])
            rows.append(row)
    if not rows:
        raise ValueError("input is empty")
    return rows


def load_questions(path):
    questions = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(questions, dict) or not questions:
        raise ValueError("questions must be a nonempty named-question object")
    for qid, q in questions.items():
        if not isinstance(qid, str) or not qid or not isinstance(q, dict):
            raise ValueError("invalid question")
        if q.get("type") not in ("choice", "score", "noul"):
            raise ValueError("pilot supports only choice, score, noul")
        if set(q) - {"type", "instructions", "criteria", "over"}:
            raise ValueError("unsupported question fields")
    return questions


def serializable(value):
    if isinstance(value, dict):
        return {k: serializable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [serializable(v) for v in value]
    if hasattr(value, "tolist"):
        return serializable(value.tolist())
    return value


def validate_response(response, questions):
    answers = response["answers"]
    if set(answers) != set(questions):
        raise ValueError("answer IDs differ from question IDs")
    for qid, q in questions.items():
        a = answers[qid]
        if a["type"] != q["type"]:
            raise ValueError("answer type mismatch")
        if q["type"] == "noul":
            if not math.isfinite(a["noul"]) or not 0 <= a["noul"] <= 1:
                raise ValueError("invalid noul")
        else:
            p = a["probabilities"]
            expected = set(q["criteria"]) if q["type"] == "choice" else {str(i) for i in range(len(q["criteria"]))}
            if set(p) != expected or any(not math.isfinite(x) or not 0 <= x <= 1 for x in p.values()):
                raise ValueError("invalid probabilities")
            if abs(sum(p.values()) - 1) > 1e-5:
                raise ValueError("probabilities do not sum to one")
            if q["type"] == "score" and (not math.isfinite(a["score"]) or not 0 <= a["score"] <= len(q["criteria"]) - 1):
                raise ValueError("invalid score")


def verify_release(model_dir):
    """Verify every inference file against the pinned release checksum manifest."""
    required = {"configuration_vela2.py", "modeling_vela2.py", "vela2_inference.py", "config.json",
                "calibration.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors.index.json",
                "model-00001-of-00001.safetensors", "broad_head.safetensors"}
    expected = {}
    for line in (model_dir / "SHA256SUMS").read_text().splitlines():
        sha, name = line.split(maxsplit=1)
        expected[name.strip()] = sha
    checked = {}
    for name in sorted(required):
        actual = file_digest(model_dir / name)
        if actual != expected[name]:
            raise ValueError(f"pinned release checksum mismatch: {name}")
        checked[name] = actual
    return checked


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", required=True, type=Path)
    ap.add_argument("--questions", required=True, type=Path)
    ap.add_argument("--model-dir", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=16, help="post-panel repeats of fixed first input")
    args = ap.parse_args()
    if args.warmup < 0 or args.repeats < 0:
        ap.error("warmup and repeats must be nonnegative")
    rows, questions = load_inputs(args.inputs), load_questions(args.questions)
    model_dir = args.model_dir.resolve(strict=True)
    hashes = verify_release(model_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output.with_suffix(args.output.suffix + ".manifest.json")
    partial = args.output.with_suffix(args.output.suffix + ".partial")
    if args.output.exists() or partial.exists() or manifest_path.exists():
        raise FileExistsError("output, partial, or manifest already exists; choose a fresh output path")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                      TOKENIZERS_PARALLELISM="false", VELA2_NOUL_CALIBRATION="0")
    # Local imports of reviewed, checksum-verified custom source; no Hub dynamic code resolution.
    sys.path.insert(0, str(model_dir))
    import torch
    from vela2_inference import Vela2
    torch.set_num_threads(4)
    torch.manual_seed(0)
    cuda = args.device.startswith("cuda")
    if cuda:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        health = torch.arange(16, device=args.device, dtype=torch.float32).reshape(4, 4)
        if float((health @ health).sum()) != 3920.0:
            raise RuntimeError("CUDA arithmetic health check failed")
        del health
        torch.cuda.synchronize()
    runtime = {p: importlib.metadata.version(p) for p in
               ("torch", "transformers", "numpy", "tokenizers", "safetensors", "huggingface-hub")}
    manifest = dict(model=MODEL_ID, revision=REVISION, model_files_sha256=hashes,
                    runner_sha256=file_digest(__file__), input_file_sha256=file_digest(args.inputs),
                    questions_file_sha256=file_digest(args.questions), questions_sha256=digest(questions),
                    row_count=len(rows), device=args.device, python=sys.version, platform=platform.platform(),
                    runtime=runtime, parameter_dtype="float32", backbone_autocast="bfloat16" if cuda else "none",
                    heads_dtype="float32", noul_calibration=False, batch_size=1, seed=0,
                    warmup_repetitions=args.warmup, status="starting", started_unix=time.time())
    if cuda:
        manifest["gpu"] = dict(name=torch.cuda.get_device_name(), capability=list(torch.cuda.get_device_capability()),
                               total_memory_bytes=torch.cuda.get_device_properties(0).total_memory)
    def save_manifest():
        manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    save_manifest()
    completed = 0
    try:
        start = time.perf_counter()
        engine = Vela2(model_dir, device=args.device, amp_bf16=cuda, batch_size=1, noul_calibration=False)
        # Force the reviewed reference path; do not install/build optional fused kernels.
        engine.run.model._fla = None
        if cuda:
            torch.cuda.synchronize()
        manifest["load_seconds"] = time.perf_counter() - start
        manifest["gated_delta_backend"] = "transformers.torch_chunk_gated_delta_rule (unwrapped reference fallback)"
        captured, renders = [], []
        original_raw, original_render = engine.predict_raw, engine._render
        def capture_raw(raw_rows):
            result = original_raw(raw_rows)
            captured.extend(serializable(result))
            return result
        def capture_render(row):
            result = original_render(row)
            renders.append({k: serializable(result[k]) for k in ("trunc", "seg_lens", "n_tokens")})
            return result
        engine.predict_raw, engine._render = capture_raw, capture_render
        warmup_start = time.perf_counter()
        for _ in range(args.warmup):
            engine.system_one(rows[0]["state"], questions)
        if cuda:
            torch.cuda.synchronize()
        manifest["warmup_seconds"] = time.perf_counter() - warmup_start
        manifest["status"] = "running"
        save_manifest()
        with partial.open("x", encoding="utf-8") as out:
            for row in rows:
                captured.clear(); renders.clear()
                if cuda:
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                start = time.perf_counter()
                error = None
                try:
                    answer = engine.system_one(row["state"], questions)
                    validate_response(answer, questions)
                    canonical(captured)  # nonfinite raw logits are invalid too
                except Exception as exc:
                    error = dict(type=type(exc).__name__, message=str(exc), fail_closed="BF16")
                    answer = None
                if cuda:
                    torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                result = dict(id=row["id"], group_id=row["group_id"], input_sha256=digest(row),
                              state_sha256=digest(row["state"]), questions_sha256=digest(questions),
                              response=answer, raw=captured.copy(), rendering=renders.copy(), seconds=elapsed)
                if isinstance(row["state"], str):
                    result["prompt_text_sha256"] = hashlib.sha256(row["state"].encode("utf-8")).hexdigest()
                    result["char_count"] = len(row["state"])
                if "split" in row:
                    result["split"] = row["split"]
                if error:
                    result.update(error=error, raw=None)
                if cuda:
                    result["cuda_memory"] = dict(allocated_bytes=torch.cuda.memory_allocated(),
                                               reserved_bytes=torch.cuda.memory_reserved(),
                                               peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                               peak_reserved_bytes=torch.cuda.max_memory_reserved())
                out.write(canonical(result) + "\n"); out.flush()
                completed += 1
                if completed % 25 == 0 or completed == len(rows):
                    print(json.dumps(dict(completed=completed, total=len(rows), last_seconds=elapsed)), flush=True)
        partial.rename(args.output)
        repeat_results = []
        for repeat in range(args.repeats):
            captured.clear(); renders.clear()
            if cuda:
                torch.cuda.synchronize()
            repeat_start = time.perf_counter()
            answer = engine.system_one(rows[0]["state"], questions)
            validate_response(answer, questions)
            if cuda:
                torch.cuda.synchronize()
            repeat_results.append(dict(repeat=repeat, id=rows[0]["id"], response=answer,
                                       raw=captured.copy(), seconds=time.perf_counter() - repeat_start))
        repeat_path = args.output.with_suffix(args.output.suffix + ".repeats.json")
        repeat_path.write_text(canonical(repeat_results), encoding="utf-8")
        manifest.update(status="complete", completed=completed, output_file_sha256=file_digest(args.output),
                        repeat_file_sha256=file_digest(repeat_path), repeats=args.repeats,
                        finished_unix=time.time())
        save_manifest()
    except BaseException as exc:
        manifest.update(status="failed", completed=completed, error_type=type(exc).__name__, error=str(exc),
                        finished_unix=time.time())
        save_manifest()
        raise


if __name__ == "__main__":
    main()
