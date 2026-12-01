"""Frozen SPARE native process-verifier baseline: prepare, preflight, run-dev, summarize-dev.
No edits/activations, new questions, generation, confirmation scoring or redistribution of model weights.
Heavy dependencies are imported only inside the relevant phase. Fixtures use invented records.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import inspect
import json
import math
import os
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

RUN_ID = "process-verifier-001"
SEED, DRAWS, MAX_ATTEMPTS = 295, 10000, 100000
SUBSETS = ("olympiadbench", "omnimath")
MODEL_REPO, MODEL_REV = "UKPLab/Qwen2.5-3b-spare-prm-math", "a4f77040cadc6a0f5f7758ec42d3f999376aef4a"
DATA_REV = "3bdcd5371ed567559a78f559c01c13a6deee7604"
DATA_SHA = {"olympiadbench": "e9d801c9f3c03f949adbfa08e90cb21ad85c0b9224bc5e98326f8215c218aa55",
            "omnimath": "e8d7cf4512c82168dae2fe48b1718069a3002e7910af1d180a27ee0d9948ba47"}
README_SHA = "d64bb69283e084c27d1f4cf299dfc6a6bb3b30844647075bff5a87ae8c9c70ae"
PROTOCOL_SHA = "cc68c3c69f3b722f044d9385c086953bde57fa1b74bb70df0c5ad898ff1454ad"
QWEN_SOURCE_SHA = "1760c628019995d3564c8572be6c5149f488b6c3aa95ceda16099c2516e146ff"
PARITY_TOL = 1e-5
LICENSE_NOTE = ("Internal research only. SPARE weight license is unverified; associated code Apache-2.0 does not license the weights. "
                "Do not redistribute original or derivative weights. SPARE: Rizvi, Zhu and Gurevych (AAAI 2026); ProcessBench: Qwen Team, Zheng et al. (2024). "
                "Subset separation does not prove pretraining-unseen data or absence of mathematical near-duplicates.")


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def sha_json(value):
    return sha_bytes(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def token_sha(ids):
    return sha_bytes(json.dumps(ids, separators=(",", ":")).encode())


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    return file_sha(path)


def emit(event, **values):
    print(json.dumps({"run_id": RUN_ID, "event": event, **values}, allow_nan=False), flush=True)


def require_hash(path, expected):
    if not Path(path).is_file() or file_sha(path) != expected:
        raise AssertionError(f"{Path(path).name}: source hash mismatch")


def offline():
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        if os.environ.get(key) != "1" and any(m in sys.modules for m in ("transformers", "huggingface_hub")):
            raise RuntimeError("offline environment must be fixed before HF imports; use a fresh process")
        os.environ[key] = "1"


def verify_model(model_dir, manifest):
    if manifest.get("repo") != MODEL_REPO or manifest.get("revision") != MODEL_REV or len(manifest.get("files", {})) != 12:
        raise AssertionError("not the root-sealed immutable SPARE model manifest")
    root = Path(model_dir).resolve(strict=True)
    result = {}
    for name, record in manifest["files"].items():
        path = root / name
        if Path(name).name != name or path.is_symlink() or not path.is_file() or path.stat().st_size != record["bytes"]:
            raise AssertionError("model file missing/unsafe or wrong size")
        require_hash(path, record["sha256"])
        result[name] = record["sha256"]
    if result.get("README.md") != README_SHA:
        raise AssertionError("model card differs from the approved native contract")
    return result


def read_card(path):
    """Extract literal strings as data; never exec model-card code."""
    require_hash(path, README_SHA)
    wanted = {"instruction", "question", "correct_generation", "incorrect_generation", "step_tag"}
    constants = {}
    for block in re.findall(r"```python\s*\n(.*?)```", Path(path).read_text(encoding="utf-8"), re.S):
        for node in ast.walk(ast.parse(block)):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in wanted:
                        if target.id in constants and constants[target.id] != node.value.value:
                            raise AssertionError("conflicting model-card string literals")
                        constants[target.id] = node.value.value
    if set(constants) != wanted or constants["step_tag"] != " ки":
        raise AssertionError("native card constants missing or changed")
    return constants


def normalized_group(problem):
    return sha_bytes(" ".join(unicodedata.normalize("NFKC", problem).casefold().split()).encode())


def known_prefix(row):
    """No final_answer_correct inference. Trailing steps never receive a label or enter a native input."""
    if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"] or not isinstance(row.get("problem"), str) or not row["problem"].strip():
        raise ValueError("invalid id/problem schema")
    steps, label = row.get("steps"), row.get("label")
    if not isinstance(steps, list) or not steps or not all(isinstance(s, str) for s in steps) or type(label) is not int or not (label == -1 or 0 <= label < len(steps)):
        raise ValueError("invalid steps/first-error label schema")
    n = len(steps) if label == -1 else label + 1
    if any(not s.strip() for s in steps[:n]):
        raise ValueError("empty known step")
    return steps[:n], [True] * n if label == -1 else [True] * label + [False]


def context_cap(config, tokenizer):
    cfg, t = config.get("max_position_embeddings"), tokenizer.model_max_length
    if type(cfg) is not int or cfg <= 0 or not isinstance(t, (int, float)) or math.isnan(t) or t <= 0:
        raise ValueError("invalid configured/tokenizer context cap")
    return int(min(8192, cfg, t if math.isfinite(t) and t < 10**20 else 8192))


def native_ids(tokenizer):
    labels = tokenizer.convert_tokens_to_ids(["-", "+"])
    encoded = tokenizer.encode(" ки")
    tag = encoded[-1] if encoded else None
    if labels != [12, 10] or tag != 1802 or len(set(labels + [tag])) != 3 or any(type(i) is not int or not 0 <= i < len(tokenizer) for i in labels + [tag]):
        raise AssertionError("native label/delimiter IDs differ from pinned tokenization proof")
    if [tokenizer.decode([i]) for i in labels] != ["-", "+"] or not "ки".endswith(tokenizer.decode([tag])) or not tokenizer.decode([tag]):
        raise AssertionError("native token decode consistency failed")
    return labels, tag


def format_native(tokenizer, instruction, problem, generation, tag_id, cap):
    """Offset AND prefix-token proof of each intended delimiter; no external BOS/EOS or truncation."""
    if "ки" in instruction or "ки" in problem:
        raise ValueError("reserved delimiter collision in system/question")
    messages = [{"role": "system", "content": instruction}, {"role": "user", "content": problem}, {"role": "assistant", "content": generation}]
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
    if hasattr(ids, "keys"):
        ids = ids["input_ids"]
    ids = list(ids)
    if not ids or len(ids) > cap:
        raise ValueError("native context exceeds cap (no truncation)")
    offsets = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    if ids != offsets["input_ids"] or len(offsets["offset_mapping"]) != len(ids):
        raise ValueError("native chat IDs differ from offset-tokenized template")
    # The generation contains reserved tags; source question/system cannot contain them, so its occurrence must be unique.
    if not generation or rendered.count(generation) != 1:
        raise ValueError("assistant content cannot be uniquely bound to native template")
    origin = rendered.index(generation)
    spans = [(origin + m.start() + 1, origin + m.end()) for m in re.finditer(re.escape(" ки"), generation)]
    positions = [i for i, token in enumerate(ids) if token == tag_id]
    if len(positions) != len(spans) or not positions:
        raise ValueError("native delimiter count/collision mismatch")
    evidence = []
    for position, (start, end) in zip(positions, spans):
        left, right = offsets["offset_mapping"][position]
        if not start <= left < right == end or tokenizer.encode(rendered[:end], add_special_tokens=False) != ids[:position + 1]:
            raise ValueError("delimiter offset/prefix is not the intended appended step boundary")
        evidence.append({"position": position, "token_offset": [left, right], "intended_span": [start, end], "prefix_token_sha256": token_sha(ids[:position + 1])})
    return {"input_ids": ids, "input_sha256": token_sha(ids), "native_text_sha256": sha_bytes(rendered.encode()), "n_tokens": len(ids),
            "tag_positions": positions, "tag_boundary_proof": evidence}


def format_row(tokenizer, card, row, tag_id, cap):
    steps, labels = known_prefix(row)
    if any("ки" in step for step in steps):
        raise ValueError("reserved delimiter collision in known step")
    gen = "".join(step + " ки\n" for step in steps)
    native = format_native(tokenizer, card["instruction"], row["problem"], gen, tag_id, cap)
    if len(native["tag_positions"]) != len(labels):
        raise ValueError("one matched native delimiter required for each complete known step")
    return {**native, "problem": row["problem"], "known_steps": steps, "known_labels": labels, "source_label": row["label"], "source_id": row["id"],
            "source_row_sha256": sha_json(row), "step_text_sha256": [sha_bytes(s.encode()) for s in steps]}


def group_sources(sources, tokenizer, card, tag_id, cap):
    groups, excluded, invalid, seen_ids = {}, [], [], defaultdict(list)
    for subset in SUBSETS:
        if not isinstance(sources[subset], list):
            raise ValueError("dataset subset is not a JSON array")
        for index, row in enumerate(sources[subset]):
            if not isinstance(row, dict) or not isinstance(row.get("problem"), str) or not row["problem"].strip():
                invalid.append({"subset": subset, "source_row_index": index, "reason": "invalid problem schema"})
                continue
            group = normalized_group(row["problem"])
            g = groups.setdefault((subset, group), {"subset": subset, "group_hash": group, "trajectories": [], "reasons": [], "source_rows": 0})
            g["source_rows"] += 1
            try:
                trajectory = format_row(tokenizer, card, row, tag_id, cap)
                trajectory.update(subset=subset, group_hash=group, source_row_index=index, trajectory_id=f"{subset}:{index}:{row['id']}")
                g["trajectories"].append(trajectory)
                seen_ids[row["id"]].append((subset, group))
            except (ValueError, AssertionError, TypeError, KeyError) as exc:
                g["reasons"].append(str(exc))
    for group in {h for s, h in groups if all((other, h) in groups for other in SUBSETS)}:
        for subset in SUBSETS:
            groups[(subset, group)]["reasons"].append("normalized cross-subset problem overlap")
    for owners in seen_ids.values():
        if len(owners) > 1:
            for owner in owners:
                groups[owner]["reasons"].append("duplicate source ID")
    eligible = {subset: [] for subset in SUBSETS}
    for g in groups.values():
        if g["reasons"]:
            excluded.append({"subset": g["subset"], "group_hash": g["group_hash"], "source_rows": g["source_rows"], "reasons": sorted(set(g["reasons"]))})
        else:
            g.pop("reasons")
            g["known_steps"] = sum(len(t["known_labels"]) for t in g["trajectories"])
            eligible[g["subset"]].append(g)
    return eligible, {"excluded_groups": excluded, "invalid_problem_rows": invalid,
                      "excluded_group_count": len(excluded), "excluded_trajectories": sum(g["source_rows"] for g in excluded) + len(invalid)}


def select_pools(eligible, group_budget=100, step_budget=1000):
    """CONFIRMATION FIRST, whole groups only; no label quota selection or trajectory cutting."""
    pools, audit = {}, []
    remaining = {s: sorted(eligible[s], key=lambda g: (sha_bytes(f"{RUN_ID}|pool|{s}|{g['group_hash']}".encode()), g["group_hash"])) for s in SUBSETS}
    for pool in ("confirmation", "development"):
        pools[pool] = []
        for subset in SUBSETS:
            accepted, used, taken = [], 0, set()
            for group in remaining[subset]:
                cost = group["known_steps"]
                ok = len(accepted) < group_budget and used + cost <= step_budget
                audit.append({"pool": pool, "subset": subset, "group_hash": group["group_hash"], "known_steps": cost,
                              "trajectories": len(group["trajectories"]), "accepted": ok,
                              "reason": "accepted" if ok else "group_budget" if len(accepted) >= group_budget else "step_budget_overflow"})
                if ok:
                    accepted.append(group)
                    taken.add(group["group_hash"])
                    used += cost
            pools[pool].extend(accepted)
            remaining[subset] = [g for g in remaining[subset] if g["group_hash"] not in taken]
    return pools, audit


def pool_counts(groups):
    def counts(gs):
        ts = [t for g in gs for t in g["trajectories"]]
        return {"groups": len(gs), "trajectories": len(ts), "known_positive": sum(sum(t["known_labels"]) for t in ts),
                "known_negative": sum(len(t["known_labels"]) - sum(t["known_labels"]) for t in ts),
                "negative_groups": sum(any(not all(t["known_labels"]) for t in g["trajectories"]) for g in gs),
                "wholly_correct_trajectories": sum(t["source_label"] == -1 for t in ts)}
    return {"total": counts(groups), "subsets": {s: counts([g for g in groups if g["subset"] == s]) for s in SUBSETS}}


def sufficiency(pools):
    stats, errors = {p: pool_counts(gs) for p, gs in pools.items()}, []
    for pool, minimum, per_subset, neg_groups in (("development", 100, 40, 60), ("confirmation", 150, 50, 100)):
        total = stats[pool]["total"]
        for key, floor in (("known_negative", minimum), ("negative_groups", neg_groups), ("known_positive", 200), ("wholly_correct_trajectories", 30)):
            if total[key] < floor:
                errors.append(f"{pool}:{key} {total[key]} < {floor}")
        for subset in SUBSETS:
            if stats[pool]["subsets"][subset]["known_negative"] < per_subset:
                errors.append(f"{pool}:{subset}:known_negative < {per_subset}")
    return stats, errors


def prepare(a):
    offline()
    out, sealed = Path(a.run_dir).resolve(), Path(a.confirmation_dir).resolve()
    if out.exists() or sealed.exists() or sealed.is_relative_to(out) or out.is_relative_to(sealed):
        raise ValueError("new development and external sealed confirmation directories must be disjoint")
    require_hash(a.protocol, PROTOCOL_SHA)
    require_hash(a.model_manifest, a.expect_model_manifest_sha256)
    manifest = read_json(a.model_manifest)
    hashes = verify_model(a.model_dir, manifest)
    card = read_card(Path(a.model_dir) / "README.md")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(a.model_dir, local_files_only=True, trust_remote_code=False)
    labels, tag = native_ids(tokenizer)
    cap = context_cap(read_json(Path(a.model_dir) / "config.json"), tokenizer)
    sources, inputs = {}, {}
    for subset in SUBSETS:
        path = getattr(a, subset)
        require_hash(path, DATA_SHA[subset])
        inputs[subset] = {"sha256": DATA_SHA[subset], "revision": DATA_REV}
        sources[subset] = read_json(path)
    eligible, exclusions = group_sources(sources, tokenizer, card, tag, cap)
    pools, selection = select_pools(eligible)
    stats, errors = sufficiency(pools)
    # Root keeps this sealed directory outside agent-accessible raw/output paths. No confirmation-scoring phase exists.
    confirmation = {"run_id": RUN_ID, "kind": "sealed_confirmation_pool", "groups": pools["confirmation"], "counts": stats["confirmation"], "license_note": LICENSE_NOTE}
    confirmation_sha = write_json(sealed / "confirmation_pool.json", confirmation)
    plan = {"run_id": RUN_ID, "kind": "development_plan", "eligible": not errors, "sufficiency_errors": errors, "counts": stats,
            "script_sha256": file_sha(__file__), "protocol_sha256": PROTOCOL_SHA, "readme_sha256": README_SHA,
            "model_manifest_sha256": a.expect_model_manifest_sha256, "model_manifest": manifest, "model_files_sha256": hashes,
            "datasets": inputs, "tokenizer": {"chat_template_sha256": sha_json(tokenizer.chat_template), "label_ids_minus_plus": labels, "tag_id": tag},
            "max_context": cap, "development_groups": pools["development"], "confirmation_pool_sha256": confirmation_sha,
            "confirmation_group_hashes": [g["group_hash"] for g in pools["confirmation"]], "selection": selection, "exclusions": exclusions,
            "settings": {"seed": SEED, "dtype": "bfloat16", "attention": "sdpa", "batch_size": 1, "repeat_per_subset": 8,
                         "group_budget_per_subset": 100, "step_budget_per_subset": 1000, "bootstrap_draws": DRAWS}, "license_note": LICENSE_NOTE}
    sha = write_json(out / "development_plan.json", plan)
    emit("prepared", eligible=not errors, plan_sha256=sha, counts=stats, errors=errors)
    return 0 if not errors else 2


def load_plan(a):
    path = Path(a.run_dir) / "development_plan.json"
    require_hash(path, a.expect_plan_sha256)
    plan = read_json(path)
    if plan.get("run_id") != RUN_ID or plan.get("kind") != "development_plan" or plan.get("script_sha256") != file_sha(__file__) or plan.get("eligible") is not True:
        raise AssertionError("ineligible plan or source differs from prepare-time freeze")
    return plan


def runtime(torch):
    import importlib.metadata as md
    import platform
    import subprocess
    return {"python": platform.python_version(), "versions": {k: md.version(k) for k in ("torch", "transformers", "safetensors", "numpy")},
            "cuda": torch.version.cuda, "gpu": [{"name": torch.cuda.get_device_name(i), "capability": list(torch.cuda.get_device_capability(i)),
                                                   "total_memory_bytes": torch.cuda.get_device_properties(i).total_memory} for i in range(torch.cuda.device_count())],
            "cudnn": torch.backends.cudnn.version(), "nvidia_smi": subprocess.run(["nvidia-smi", "--query-gpu=driver_version,name,memory.total", "--format=csv,noheader"],
                                                                                capture_output=True, text=True, check=True, timeout=30).stdout.strip(),
            "sdpa": {k: getattr(torch.backends.cuda, k)() for k in ("flash_sdp_enabled", "mem_efficient_sdp_enabled", "math_sdp_enabled", "cudnn_sdp_enabled")},
            "tf32": {"matmul": torch.backends.cuda.matmul.allow_tf32, "cudnn": torch.backends.cudnn.allow_tf32,
                     "float32_matmul_precision": torch.get_float32_matmul_precision()}, "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "seed": SEED, "batch_size": 1, "dtype": "bfloat16", "attention": "sdpa", "forward": "causal all known steps; native tensor logits_to_keep at delimiter positions"}


def load_native(a, plan):
    offline()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError("native baseline requires CUDA; HPC model work must use Slurm")
    verify_model(a.model_dir, plan["model_manifest"])
    torch.manual_seed(SEED)
    started = time.monotonic()
    model = AutoModelForCausalLM.from_pretrained(a.model_dir, torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True, trust_remote_code=False).to("cuda:0").eval()
    if type(model).__name__ != "Qwen2ForCausalLM" or getattr(model.config, "_attn_implementation", None) != "sdpa":
        raise AssertionError("native model/SDPA contract mismatch")
    if {str(p.dtype) for p in model.parameters()} != {"torch.bfloat16"} or any(p.device.type != "cuda" for p in model.parameters()):
        raise AssertionError("all model weights must be BF16 on CUDA")
    if any(m._forward_hooks or m._forward_pre_hooks or m._backward_hooks for m in model.modules()):
        raise AssertionError("model hooks are not permitted")
    source = inspect.getsourcefile(type(model))
    if source is None or file_sha(source) != QWEN_SOURCE_SHA or "logits_to_keep" not in inspect.signature(model.forward).parameters:
        raise AssertionError("unreviewed Qwen forward implementation or selected-position API unavailable; stop for source review")
    tokenizer = AutoTokenizer.from_pretrained(a.model_dir, local_files_only=True, trust_remote_code=False)
    if native_ids(tokenizer) != (plan["tokenizer"]["label_ids_minus_plus"], plan["tokenizer"]["tag_id"]) or sha_json(tokenizer.chat_template) != plan["tokenizer"]["chat_template_sha256"]:
        raise AssertionError("tokenizer differs from preparation")
    rt = runtime(torch)
    rt.update(qwen_source_sha256=QWEN_SOURCE_SHA, model_class=type(model).__name__, model_files_sha256=plan["model_files_sha256"],
              tokenizer=plan["tokenizer"], max_context=plan["max_context"])
    return model, tokenizer, torch, rt, time.monotonic() - started


def selected_logits(model, ids, positions, label_ids, torch, full=False):
    """One causal forward per complete trajectory. Only +/- FP32 logits leave this scope."""
    x = torch.tensor([ids], dtype=torch.long, device="cuda:0")
    pos = torch.tensor(positions, dtype=torch.long, device=x.device)
    with torch.inference_mode():
        if full:
            # Literal README route, used ONLY for its two short public examples during parity.
            logits = model(x).logits[:, :, label_ids]
            result = logits[:, pos, :].float().cpu()
        else:
            output = model(x, logits_to_keep=pos)
            logits = output.logits
            if logits.shape[:2] != (1, len(positions)) or logits.dtype != torch.bfloat16:
                raise AssertionError("selected-position shape/activation dtype differs from reviewed native API")
            result = logits[:, :, label_ids].float().cpu()
    return result[0].tolist()


def score_logits(minus, plus):
    """Documented FP32 subtraction and stable two-logit softmax; exact margin tie is negative."""
    import numpy as np
    if type(minus) not in (int, float) or type(plus) not in (int, float):
        raise ValueError("native logits must be numeric scalars, not booleans/coercible strings")
    minus, plus = np.float32(minus), np.float32(plus)
    if not np.isfinite(minus) or not np.isfinite(plus):
        raise ValueError("nonfinite native logit invalidates the run")
    margin = np.float32(plus - minus)
    maximum = np.maximum(minus, plus)
    neg, pos = np.exp(np.float32(minus - maximum)), np.exp(np.float32(plus - maximum))
    prob = np.float32(pos / np.float32(neg + pos))
    if not np.isfinite(margin) or not np.isfinite(prob):
        raise ValueError("nonfinite FP32 margin/probability invalidates the run")
    return {"logit_minus": float(minus), "logit_plus": float(plus), "margin": float(margin), "probability_plus": float(prob), "positive": bool(margin > 0)}


def public_examples(tokenizer, card, plan):
    output = {}
    for name, count in (("correct_generation", 3), ("incorrect_generation", 2)):
        native = format_native(tokenizer, card["instruction"], card["question"], card[name], plan["tokenizer"]["tag_id"], plan["max_context"])
        if len(native["tag_positions"]) != count:
            raise AssertionError("public README example tag count changed")
        output[name] = native
    return output


def preflight(a):
    plan = load_plan(a)
    out = Path(a.run_dir) / "preflight.json"
    if out.exists():
        raise FileExistsError(out)
    record = {"run_id": RUN_ID, "kind": "native_preflight", "plan_sha256": a.expect_plan_sha256, "completed": False, "script_sha256": file_sha(__file__),
              "tolerance": PARITY_TOL, "created_unix": time.time(), "license_note": LICENSE_NOTE}
    try:
        model, tokenizer, torch, rt, load_time = load_native(a, plan)
        record.update(runtime=rt, load_seconds=load_time, examples={})
        torch.cuda.reset_peak_memory_stats()
        native_check = read_json(a.tokenization_check)
        if native_check.get("readme_sha256") != README_SHA or native_check.get("label_token_ids") != plan["tokenizer"]["label_ids_minus_plus"] or native_check.get("delimiter_id") != plan["tokenizer"]["tag_id"]:
            raise AssertionError("published tokenization metadata does not bind this native tokenizer")
        record["tokenization_check_sha256"] = file_sha(a.tokenization_check)
        examples = public_examples(tokenizer, read_card(Path(a.model_dir) / "README.md"), plan)
        for name, example in examples.items():
            expected = native_check["examples"][name]
            if (example["n_tokens"], example["tag_positions"], example["input_sha256"]) != (expected["prompt_tokens"], expected["step_positions"], expected["input_sha256"]):
                raise AssertionError("native example IDs/positions differ from tokenization proof")
            start = time.monotonic()
            selected = selected_logits(model, example["input_ids"], example["tag_positions"], plan["tokenizer"]["label_ids_minus_plus"], torch)
            torch.cuda.synchronize()
            selected_seconds = time.monotonic() - start
            start = time.monotonic()
            full = selected_logits(model, example["input_ids"], example["tag_positions"], plan["tokenizer"]["label_ids_minus_plus"], torch, full=True)
            torch.cuda.synchronize()
            full_seconds = time.monotonic() - start
            if len(selected) != len(example["tag_positions"]) or len(full) != len(selected) or any(len(pair) != 2 for pair in selected + full):
                raise AssertionError("parity outputs do not cover exactly the native tag positions")
            delta = max(abs(x - y) for a_, b_ in zip(selected, full) for x, y in zip(a_, b_))
            scores_s, scores_f = [score_logits(*x) for x in selected], [score_logits(*x) for x in full]
            record["examples"][name] = {"tag_positions": example["tag_positions"], "input_sha256": example["input_sha256"], "selected_logits": selected, "full_logits": full,
                                        "max_absolute_fp32_logit_difference": delta, "probability_differences": [s["probability_plus"] - f["probability_plus"] for s, f in zip(scores_s, scores_f)],
                                        "selected_seconds": selected_seconds, "full_seconds": full_seconds}
            if not math.isfinite(delta) or delta > PARITY_TOL:
                raise AssertionError("native selected-position/full-logit parity failed; no tolerance relaxation")
        record["source_unchanged"] = verify_model(a.model_dir, plan["model_manifest"]) == plan["model_files_sha256"]
        record.update(peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(), peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(), peak_rss_bytes=rss_bytes())
        record["completed"] = bool(record["source_unchanged"])
    except BaseException as exc:
        record["error"] = repr(exc)
        raise
    finally:
        record["finished_unix"] = time.time()
        write_json(out, record)
    emit("preflight_passed", preflight_sha256=file_sha(out))
    return 0


def trajectories(plan):
    return [t for g in plan["development_groups"] for t in g["trajectories"]]


def require_preflight(proof, plan_sha):
    if (proof.get("run_id") != RUN_ID or proof.get("kind") != "native_preflight" or proof.get("completed") is not True or proof.get("error")
            or proof.get("plan_sha256") != plan_sha or proof.get("script_sha256") != file_sha(__file__) or proof.get("tolerance") != PARITY_TOL
            or proof.get("source_unchanged") is not True or not proof.get("runtime") or set(proof.get("examples", {})) != {"correct_generation", "incorrect_generation"}):
        raise AssertionError("development requires complete source/plan-bound native parity evidence")
    for name, n in (("correct_generation", 3), ("incorrect_generation", 2)):
        example = proof["examples"][name]
        selected, full = example.get("selected_logits", []), example.get("full_logits", [])
        if len(selected) != n or len(full) != n or len(example.get("tag_positions", [])) != n or any(len(pair) != 2 for pair in selected + full):
            raise AssertionError("native parity proof has incomplete per-tag evidence")
        for pair in selected + full:
            score_logits(*pair)
        delta = max(abs(x - y) for a, b in zip(selected, full) for x, y in zip(a, b))
        if delta > PARITY_TOL or example.get("max_absolute_fp32_logit_difference") != delta:
            raise AssertionError("native parity proof recomputation failed")


def repeat_trajectories(plan):
    return [t for subset in SUBSETS for t in [t for t in trajectories(plan) if t["subset"] == subset][:8]]


def step_records(trajectory, logits, plan_sha, model_sha, phase):
    if len(logits) != len(trajectory["known_labels"]):
        raise ValueError("native output step count differs from frozen complete known trajectory")
    result = []
    for j, (label, pair) in enumerate(zip(trajectory["known_labels"], logits)):
        if len(pair) != 2:
            raise ValueError("native output lacks both +/- logits")
        result.append({"run_id": RUN_ID, "plan_sha256": plan_sha, "model_manifest_sha256": model_sha, "phase": phase,
                       **{k: trajectory[k] for k in ("trajectory_id", "group_hash", "subset", "source_id", "source_row_index", "source_row_sha256", "source_label", "input_sha256")},
                       "step_index": j, "step_text_sha256": trajectory["step_text_sha256"][j], "tag_position": trajectory["tag_positions"][j], "known_positive": label,
                       "label_provenance": "original all-positive label=-1" if trajectory["source_label"] == -1 else "original zero-based first-error prefix only",
                       **score_logits(*pair)})
    return result


def run_dev(a):
    plan = load_plan(a)
    root = Path(a.run_dir)
    if any((root / n).exists() for n in ("development_primary.jsonl", "development_repeat.jsonl", "development_run.json")):
        raise FileExistsError("development outputs exist; no overwrite/retry in place")
    require_hash(root / "preflight.json", a.expect_preflight_sha256)
    proof = read_json(root / "preflight.json")
    require_preflight(proof, a.expect_plan_sha256)
    record = {"run_id": RUN_ID, "kind": "development_run", "plan_sha256": a.expect_plan_sha256, "preflight_sha256": a.expect_preflight_sha256,
              "script_sha256": file_sha(__file__), "completed": False, "created_unix": time.time(), "phases": {}, "license_note": LICENSE_NOTE}
    try:
        model, tokenizer, torch, rt, load_seconds = load_native(a, plan)
        record.update(runtime=rt, load_seconds=load_seconds)
        if rt != proof["runtime"]:
            raise AssertionError("development runtime differs from native parity proof")
        card = read_card(Path(a.model_dir) / "README.md")
        torch.cuda.reset_peak_memory_stats()
        totals = {}
        for phase, items in (("primary", trajectories(plan)), ("repeat", repeat_trajectories(plan))):
            started, nsteps, ntokens = time.monotonic(), 0, 0
            with (root / f"development_{phase}.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
                for t in items:
                    row = {"id": t["source_id"], "problem": t["problem"], "steps": t["known_steps"], "label": t["source_label"]}
                    native = format_row(tokenizer, card, row, plan["tokenizer"]["tag_id"], plan["max_context"])
                    if any(native[k] != t[k] for k in ("input_ids", "input_sha256", "native_text_sha256", "tag_positions", "tag_boundary_proof", "known_labels", "step_text_sha256")):
                        raise AssertionError("native re-tokenization differs from frozen selected trajectory")
                    logits = selected_logits(model, t["input_ids"], t["tag_positions"], plan["tokenizer"]["label_ids_minus_plus"], torch)
                    rows = step_records(t, logits, a.expect_plan_sha256, plan["model_manifest_sha256"], phase)
                    for r in rows:
                        stream.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
                    stream.flush()
                    nsteps += len(rows)
                    ntokens += t["n_tokens"]
            torch.cuda.synchronize()
            totals[phase] = {"seconds": time.monotonic() - started, "trajectories": len(items), "known_steps": nsteps, "input_tokens": ntokens}
        record["phases"] = totals
        record["source_unchanged"] = verify_model(a.model_dir, plan["model_manifest"]) == plan["model_files_sha256"]
        record["files"] = {n: file_sha(root / n) for n in ("development_primary.jsonl", "development_repeat.jsonl")}
        record["integrity"] = validate_raw(plan, a.expect_plan_sha256, read_lines(root / "development_primary.jsonl"), read_lines(root / "development_repeat.jsonl"))
        record.update(peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(), peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(), peak_rss_bytes=rss_bytes())
        record["completed"] = bool(record["source_unchanged"] and record["integrity"]["passed"])
        if not record["completed"]:
            raise AssertionError("source preservation/exact repeat integrity failed")
    except BaseException as exc:
        record["error"] = repr(exc)
        raise
    finally:
        record["finished_unix"] = time.time()
        write_json(root / "development_run.json", record)
    emit("development_complete", trajectories=totals["primary"]["trajectories"], known_steps=totals["primary"]["known_steps"])
    return 0


def rss_bytes():
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def read_lines(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def validate_raw(plan, plan_sha, primary, repeat):
    errors, indexed = [], {}
    for phase, rows, items in (("primary", primary, trajectories(plan)), ("repeat", repeat, repeat_trajectories(plan))):
        expected = {(t["trajectory_id"], j): (t, j) for t in items for j in range(len(t["known_labels"]))}
        if any(not isinstance(r, dict) or not isinstance(r.get("trajectory_id"), str) or type(r.get("step_index")) is not int for r in rows):
            errors.append(f"{phase}: malformed known-step key schema")
            continue
        keys = [(r.get("trajectory_id"), r.get("step_index")) for r in rows]
        if len(keys) != len(set(keys)) or set(keys) != set(expected):
            errors.append(f"{phase}: missing/duplicate/extra known-step keys")
            continue
        for row in rows:
            key = row["trajectory_id"], row["step_index"]
            t, j = expected[key]
            try:
                if type(row.get("known_positive")) is not bool or type(row.get("positive")) is not bool or type(row.get("source_label")) is not int:
                    raise ValueError("invalid raw label/decision types")
                expected_row = step_records(t, [[row["logit_minus"], row["logit_plus"]] if k == j else [0, 0] for k in range(len(t["known_labels"]))],
                                            plan_sha, plan["model_manifest_sha256"], phase)[j]
                if row != expected_row:
                    errors.append(f"{phase}: identity/label/score mismatch")
                indexed[(phase, *key)] = row
            except (ValueError, TypeError, KeyError):
                errors.append(f"{phase}: malformed/nonfinite record")
    if not errors:
        for row in repeat:
            original = indexed[("primary", row["trajectory_id"], row["step_index"])]
            if any(row[k] != original[k] for k in ("logit_minus", "logit_plus", "margin", "probability_plus", "positive")):
                errors.append("repeat: exact saved +/- logit/decision mismatch")
    return {"passed": not errors, "errors": errors[:50], "n_errors": len(errors), "primary_steps": len(primary), "repeat_steps": len(repeat), "repeats_exact": not errors}


def classify(rows, tau=0.0):
    out = []
    for row in rows:
        out.append({**row, "positive": row["margin"] > tau})
    return out


def class_counts(rows):
    pos = sum(r["known_positive"] for r in rows)
    neg = len(rows) - pos
    fn = sum(r["known_positive"] and not r["positive"] for r in rows)
    fp = sum(not r["known_positive"] and r["positive"] for r in rows)
    return {"known_positive": pos, "known_negative": neg, "false_negative": fn, "false_positive": fp,
            "true_positive": pos - fn, "true_negative": neg - fp,
            "balanced_step_accuracy": float((Fraction(pos - fn, pos) + Fraction(neg - fp, neg)) / 2) if pos and neg else None,
            "raw_step_accuracy": (len(rows) - fn - fp) / len(rows) if rows else None}


def metrics(rows):
    by = defaultdict(list)
    for row in rows:
        by[row["trajectory_id"]].append(row)
    first_error, all_correct = [], []
    for values in by.values():
        values.sort(key=lambda r: r["step_index"])
        if values[0]["source_label"] == -1:
            all_correct.append(all(r["positive"] for r in values))
        else:
            first_error.append(all(r["positive"] for r in values[:-1]) and not values[-1]["positive"])
    frac = lambda values: {"successes": sum(values), "n": len(values), "rate": sum(values) / len(values) if values else None}
    err, correct = frac(first_error), frac(all_correct)
    errors = [r for r in rows if r["positive"] != r["known_positive"]]
    return {**class_counts(rows), "groups": len({(r["subset"], r["group_hash"]) for r in rows}), "trajectories": len(by),
            "subsets": {s: {**class_counts([r for r in rows if r["subset"] == s]),
                            "groups": len({r["group_hash"] for r in rows if r["subset"] == s}),
                            "trajectories": len({r["trajectory_id"] for r in rows if r["subset"] == s})} for s in SUBSETS},
            "truncated_first_error": err, "wholly_correct_no_false_flag": correct,
            "truncated_metric_macro_mean": (err["rate"] + correct["rate"]) / 2 if err["rate"] is not None and correct["rate"] is not None else None,
            "wrong_known_steps": len(errors), "groups_with_errors": len({(r["subset"], r["group_hash"]) for r in errors}),
            "headroom": len(errors) >= 20 and len({(r["subset"], r["group_hash"]) for r in errors}) >= 10,
            "metric_note": "known-label prefixes only, not official ProcessBench F1 or full post-error trajectory correctness"}


def encode_threshold(tau):
    return {"kind": "finite", "value": tau} if math.isfinite(tau) else {"kind": "negative_infinity" if tau < 0 else "positive_infinity"}


def threshold_search(rows):
    """Exact rational balanced-accuracy search; strict margin > tau, then smallest |tau|, then smaller tau."""
    if any(not math.isfinite(r["margin"]) for r in rows):
        raise ValueError("nonfinite margin")
    pos, neg = sum(r["known_positive"] for r in rows), sum(not r["known_positive"] for r in rows)
    if not pos or not neg:
        raise ValueError("threshold comparator requires both known classes")
    buckets = defaultdict(lambda: [0, 0])
    for r in rows:
        buckets[r["margin"]][0 if r["known_positive"] else 1] += 1
    candidates = sorted(set(buckets) | {-math.inf, 0.0, math.inf})
    tp, fp, best = pos, neg, None
    for tau in candidates:
        if tau in buckets:
            a, b = buckets[tau]
            tp, fp = tp - a, fp - b
        score = (Fraction(tp, pos) + Fraction(neg - fp, neg)) / 2
        key = (-score, abs(tau), tau)
        if best is None or key < best[0]:
            best = key, tau, score
    return {"threshold": encode_threshold(best[1]), "tau": best[1], "search_count": len(candidates), "known_positive": pos, "known_negative": neg,
            "exact_balanced_accuracy": str(best[2]), "optimistic_in_sample_dev": True, "selection": "max exact rational BA, smallest abs(tau), smaller tau"}


def cluster_bootstrap(rows, threshold_rows, draws=DRAWS, max_attempts=MAX_ATTEMPTS):
    import numpy as np
    grouped = []
    for subset in SUBSETS:
        ids = sorted({r["group_hash"] for r in rows if r["subset"] == subset})
        if not ids:
            raise ValueError("bootstrap requires selected groups from both subsets")
        a, b = [], []
        for group in ids:
            for values, data in ((a, rows), (b, threshold_rows)):
                c = class_counts([r for r in data if r["subset"] == subset and r["group_hash"] == group])
                values.append([c["known_positive"], c["true_positive"], c["known_negative"], c["true_negative"]])
        grouped.append((np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64)))
    rng, samples, attempts, digest = np.random.default_rng(SEED), [], 0, hashlib.sha256()
    while len(samples) < draws and attempts < max_attempts:
        attempts += 1
        total = np.zeros((2, 4), dtype=np.int64)
        indices = []
        for a, b in grouped:
            idx = rng.integers(0, len(a), size=len(a))
            indices.append(idx.tolist())
            total += np.stack((a[idx].sum(axis=0), b[idx].sum(axis=0)))
        if (total[:, (0, 2)] == 0).any():
            continue
        digest.update(json.dumps(indices, separators=(",", ":")).encode() + b"\n")
        samples.append(0.5 * (total[:, 1] / total[:, 0] + total[:, 3] / total[:, 2]))
    result = {"draws": len(samples), "attempts": attempts, "redraws_missing_class": attempts - len(samples), "seed": SEED,
              "unit": "problem group within subset; all trajectories and known steps together", "percentile_method": "linear", "resample_indices_sha256": digest.hexdigest()}
    if len(samples) != draws:
        return {**result, "status": "UNAVAILABLE_MAX_ATTEMPTS", "canonical_ci95": None, "threshold_ci95": None}
    ci = np.quantile(np.asarray(samples), [0.025, 0.975], axis=0, method="linear")
    return {**result, "status": "COMPLETE", "canonical_ci95": ci[:, 0].tolist(), "threshold_ci95": ci[:, 1].tolist()}


def summarize_dev(a):
    plan = load_plan(a)
    root = Path(a.run_dir)
    record = read_json(root / "development_run.json")
    if record.get("run_id") != RUN_ID or record.get("kind") != "development_run" or record.get("completed") is not True or record.get("error") or record.get("plan_sha256") != a.expect_plan_sha256 or record.get("script_sha256") != file_sha(__file__) or record.get("source_unchanged") is not True \
            or set(record.get("files", {})) != {"development_primary.jsonl", "development_repeat.jsonl"}:
        raise AssertionError("no complete source-preserving development run")
    for name, sha in record["files"].items():
        require_hash(root / name, sha)
    require_hash(root / "preflight.json", record["preflight_sha256"])
    proof = read_json(root / "preflight.json")
    require_preflight(proof, a.expect_plan_sha256)
    if proof.get("runtime") != record.get("runtime") or proof.get("completed") is not True:
        raise AssertionError("native preflight/runtime binding mismatch")
    primary, repeat = read_lines(root / "development_primary.jsonl"), read_lines(root / "development_repeat.jsonl")
    integrity = validate_raw(plan, a.expect_plan_sha256, primary, repeat)
    if not integrity["passed"]:
        raise ValueError("raw development output integrity failed")
    fit = threshold_search(primary)
    tau = fit.pop("tau")
    threshold_rows = classify(primary, tau)
    bound = {"run_id": RUN_ID, "kind": "frozen_development_threshold", "plan_sha256": a.expect_plan_sha256, "development_run_sha256": file_sha(root / "development_run.json"),
             "script_sha256": file_sha(__file__), "source": "DEVELOPMENT ONLY", **fit}
    threshold_sha = write_json(root / "development_threshold.json", bound)
    summary = {"run_id": RUN_ID, "kind": "development_summary", "plan_sha256": a.expect_plan_sha256, "development_run_sha256": bound["development_run_sha256"],
               "script_sha256": file_sha(__file__), "threshold_sha256": threshold_sha, "counts": plan["counts"]["development"], "integrity": integrity,
               "canonical": metrics(primary), "dev_threshold_comparator": metrics(threshold_rows), "threshold": fit,
               "bootstrap": cluster_bootstrap(primary, threshold_rows), "runtime": record["runtime"], "cost": {k: record.get(k) for k in ("load_seconds", "phases", "peak_gpu_allocated_bytes", "peak_gpu_reserved_bytes", "peak_rss_bytes")},
               "next_phase": "Astra decision only: no edits/activations or confirmation scoring authorized by this script", "license_note": LICENSE_NOTE}
    sha = write_json(root / "development_summary.json", summary)
    emit("development_summarized", summary_sha256=sha, canonical_headroom=summary["canonical"]["headroom"], residual_headroom=summary["dev_threshold_comparator"]["headroom"])
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="phase", required=True)
    p = sub.add_parser("prepare")
    for name in ("run-dir", "confirmation-dir", "protocol", "model-manifest", "expect-model-manifest-sha256", "model-dir", "olympiadbench", "omnimath"):
        p.add_argument("--" + name, required=True)
    for name in ("preflight", "run-dev", "summarize-dev"):
        p = sub.add_parser(name)
        p.add_argument("--run-dir", required=True)
        p.add_argument("--expect-plan-sha256", required=True)
        if name != "summarize-dev":
            p.add_argument("--model-dir", required=True)
        if name == "preflight":
            p.add_argument("--tokenization-check", required=True)
        if name == "run-dev":
            p.add_argument("--expect-preflight-sha256", required=True)
    # No confirmation CLI: a separate frozen final-program manifest and explicit authorization are required.
    args = parser.parse_args(argv)
    return {"prepare": prepare, "preflight": preflight, "run-dev": run_dev, "summarize-dev": summarize_dev}[args.phase](args)


if __name__ == "__main__":
    raise SystemExit(main())
