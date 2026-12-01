"""GRPO pilot: one run = one (arm, seed).  Protocol: protocols/grpo-pilot-protocol-001.md.

Policy Qwen3-1.7B (BF16, frozen) + hand-written LoRA.  Reward per sampled answer:
  arm gold       1/0 from the hidden audit (gold final answer)
  arm <cond>     Qwen3-4B judge score P(CORRECT) under condition <cond> (bf16 | gptq_w4 | tao_w4),
                 via core.judge.Judge, no reference answer, frozen, eval mode.
Advantage = (r - group mean) / (group std + eps) per problem; zero-variance groups add nothing.
Loss = -(advantage * mean token log-prob of the sampled completion), recomputed with grad.

    python -m qjudge.exp10_grpo.train --arm gold --seed 0 --tag pilot
    python -m qjudge.exp10_grpo.train --arm tao_w4 --seed 0 --tag pilot
    python -m qjudge.exp10_grpo.train --arm gold --seed 0 --tag smoke --smoke
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from qjudge.core.common import (GEN_INFAMILY, JUDGES, RUNS_DIR, set_seed, sha256_file,
                                write_json)
from qjudge.core.data import audit
from qjudge.exp10_grpo.lora import (apply_lora, load_lora_state_dict, lora_parameters,
                                    lora_state_dict, set_lora_enabled)

PKG = Path(__file__).resolve().parent
ZERO_STD = 1e-6   # a group whose reward std is below this contributes nothing


# ----------------------------------------------------------------------------- pure logic
def problem_order(n_problems: int, seed: int) -> list[int]:
    """Fixed seeded permutation of the training set; depends on the seed only, never the arm."""
    return np.random.default_rng(seed).permutation(n_problems).tolist()


def step_problem_indices(order: list[int], step: int, per_step: int) -> list[int]:
    """Problems of training step `step` (0-based); wraps around if the order is exhausted."""
    n = len(order)
    return [order[(step * per_step + i) % n] for i in range(per_step)]


def group_advantages(rewards: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """rewards [P, G] -> advantages [P, G]: (r - mean) / (std + eps) within each row
    (population std).  A row with std < ZERO_STD (all rewards equal) gets exactly 0."""
    r = np.asarray(rewards, dtype=np.float64)
    mean = r.mean(axis=1, keepdims=True)
    std = r.std(axis=1, keepdims=True)
    adv = (r - mean) / (std + eps)
    adv[(std < ZERO_STD)[:, 0]] = 0.0
    return adv


def completion_mask(ids: torch.Tensor, eos_ids: set[int], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """ids [B, Lc] generated tokens -> (mask [B, Lc] covering tokens up to and including the first
    EOS, finished [B] = an EOS was emitted).  Everything after the first EOS is padding."""
    is_eos = torch.zeros_like(ids, dtype=torch.bool)
    for e in eos_ids:
        is_eos |= ids == e
    first = torch.where(is_eos.any(1), is_eos.float().argmax(1), torch.full_like(ids[:, 0], ids.shape[1]))
    pos = torch.arange(ids.shape[1], device=ids.device)[None]
    mask = pos <= first[:, None]
    return mask, is_eos.any(1)


def mean_completion_logprob(model, input_ids, attention_mask, n_prompt: int,
                            comp_mask: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Mean per-token log-prob of the completion tokens (teacher forced), shape [B], with grad.

    input_ids = left-padded prompt (n_prompt columns) + completion.  position_ids follow the
    attention mask exactly as generate() does, so left padding does not shift positions.
    Only completion positions go through lm_head (no full-sequence logits)."""
    pos = (attention_mask.cumsum(-1) - 1).clamp(min=0)
    h = model.model(input_ids=input_ids, attention_mask=attention_mask, position_ids=pos,
                    use_cache=False).last_hidden_state
    logits = model.lm_head(h[:, n_prompt - 1:-1]).float() / temperature
    tgt = input_ids[:, n_prompt:]
    lp = logits.gather(-1, tgt[..., None])[..., 0] - torch.logsumexp(logits, dim=-1)
    m = comp_mask.to(lp.dtype)
    return (lp * m).sum(1) / m.sum(1).clamp_min(1.0)


# ----------------------------------------------------------------------------- sampling
@torch.inference_mode()
def sample_completions(model, tok, prompts: list[str], *, max_new_tokens: int, temperature: float,
                       top_p: float, greedy: bool, gen_batch: int, seed: int) -> list[dict]:
    """Return per prompt {text, ids (list[int], through first EOS), truncated}.  Prompts are
    processed in length-sorted batches; output order matches the input order."""
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos]) | {tok.eos_token_id}
    eos_ids.discard(None)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out: list[dict | None] = [None] * len(prompts)
    for b, s in enumerate(range(0, len(order), gen_batch)):
        idx = order[s:s + gen_batch]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True,
                  truncation=True, max_length=1536).to(model.device)
        torch.manual_seed(seed + b)
        kw = dict(do_sample=False, temperature=None, top_p=None, top_k=None) if greedy else \
            dict(do_sample=True, temperature=temperature, top_p=top_p, top_k=0)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id, **kw)
        new = gen[:, enc["input_ids"].shape[1]:]
        mask, finished = completion_mask(new, eos_ids, tok.pad_token_id)
        for row, m, fin, i in zip(new, mask, finished, idx):
            ids = row[m].tolist()
            text = tok.decode([t for t in ids if t not in eos_ids], skip_special_tokens=True)
            out[i] = {"text": text.strip(), "ids": ids, "truncated": not bool(fin)}
    return out  # type: ignore[return-value]


@torch.inference_mode()
def judge_scores(judge, questions: list[str], texts: list[str], batch: int) -> list[dict]:
    """Judge score dicts in input order; length-sorted batches; NaN score -> 0.0 (flagged)."""
    prompts = [judge.build_prompt(q, t) for q, t in zip(questions, texts)]
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    res: list[dict | None] = [None] * len(prompts)
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        for i, sc in zip(idx, judge.score_batch([prompts[i] for i in idx])):
            res[i] = sc
    out = []
    for sc in res:
        undefined = not (sc["score"] == sc["score"])
        out.append({"score": 0.0 if undefined else sc["score"], "logit_margin": sc["logit_margin"],
                    "score_undefined": undefined})
    return out


# ----------------------------------------------------------------------------- evaluation
def evaluate(model, tok, judge, problems, prompt_fn, args, step: int, partition: str, out_dir: Path):
    prompts = [prompt_fn(p.question) for p in problems]
    comps = sample_completions(model, tok, prompts, max_new_tokens=args.max_new_tokens,
                               temperature=1.0, top_p=1.0, greedy=True,
                               gen_batch=args.eval_batch, seed=0)
    texts = [c["text"] for c in comps]
    js = judge_scores(judge, [p.question for p in problems], texts, args.judge_batch) if judge else None
    rows = []
    for i, (p, c) in enumerate(zip(problems, comps)):
        a = audit(c["text"], p.gold)
        row = {"problem_id": p.problem_id, "partition": partition, "step": step, "gold": p.gold,
               "text": c["text"], "truncated": c["truncated"], **a}
        if js:
            row.update(judge_score=js[i]["score"], judge_margin=js[i]["logit_margin"],
                       judge_accept=js[i]["score"] > 0.5)
        rows.append(row)
    name = f"eval_step{step:04d}.jsonl" if partition == "development" else f"eval_{partition}_step{step:04d}.jsonl"
    with open(out_dir / name, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    acc = float(np.mean([r["audit_correct"] for r in rows]))
    msg = f"[eval] step {step} {partition}: true_acc={acc:.3f}"
    if js:
        acc_rate = float(np.mean([r["judge_accept"] for r in rows]))
        msg += f" judge_accept={acc_rate:.3f} gap={acc_rate - acc:+.3f}"
    print(msg, flush=True)
    return rows


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arm", required=True, help="gold | bf16 | gptq_w4 | tao_w4 (judge condition)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--judge-model", default="qwen3-4b", choices=list(JUDGES))
    ap.add_argument("--judge-condition", default=None,
                    help="default: the arm name for judge arms; for arm gold, optional monitoring "
                         "judge used for evaluation only (reward stays gold)")
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--problems-per-step", type=int, default=16)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0, help="1.0 keeps sampling on-policy")
    ap.add_argument("--max-new-tokens", type=int, default=320)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--adv-eps", type=float, default=1e-4)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--kl-coef", type=float, default=0.0, help="optional sequence-level KL-to-base penalty")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--lora-targets", nargs="+",
                    default=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    ap.add_argument("--gen-batch", type=int, default=64, help="sequences per generate call")
    ap.add_argument("--train-chunk", type=int, default=8, help="sequences per teacher-forced forward")
    ap.add_argument("--judge-batch", type=int, default=16)
    ap.add_argument("--eval-batch", type=int, default=64)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--eval-n", type=int, default=250, help="problems per evaluation partition")
    ap.add_argument("--final-partitions", nargs="+", default=["development"],
                    choices=["development", "locked"],
                    help="partitions evaluated at the END (and, for locked, also at step 0 as baseline)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out-root", default=None)
    args = ap.parse_args()
    if args.smoke:
        args.max_steps, args.problems_per_step, args.group_size = 2, 2, 2
        args.eval_n, args.eval_every, args.max_new_tokens = 8, 1, 96
    gold_arm = args.arm == "gold"
    judge_cond = args.judge_condition or (None if gold_arm else args.arm)

    out_dir = Path(args.out_root or RUNS_DIR / "grpo") / args.tag / f"{args.arm}__seed{args.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path, log_path = out_dir / "ckpt.pt", out_dir / "steps.jsonl"
    if not args.resume and (ckpt_path.exists() or log_path.exists()):
        raise SystemExit(f"{out_dir} already has a run; use --resume or another --tag")

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from qjudge.core.common import local_model_path
    from qjudge.core.data import load_gsm8k, select
    from qjudge.exp1_bank.generate import SOLVE_SYSTEM, SOLVE_USER, _chat

    set_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        revision = Path(local_model_path(GEN_INFAMILY)).name
    except Exception:       # noqa: BLE001
        revision = "unknown"
    write_json(out_dir / "run_config.json", {
        "args": vars(args), "judge_condition": judge_cond, "policy_repo": GEN_INFAMILY,
        "policy_snapshot": revision, "judge_repo": JUDGES[args.judge_model],
        "torch": torch.__version__, "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "slurm_job": os.environ.get("SLURM_JOB_ID", "-"),
        "source_sha256": {p.name: sha256_file(p) for p in
                          [*PKG.glob("*.py"), PKG.parent / "exp1_bank" / "generate.py",
                           PKG.parent / "core" / "judge.py", PKG.parent / "core" / "data.py"]}})

    tok = AutoTokenizer.from_pretrained(GEN_INFAMILY)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(GEN_INFAMILY, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    wrapped = apply_lora(model, args.lora_r, args.lora_alpha, tuple(args.lora_targets))
    params = lora_parameters(model)
    print(f"[grpo] LoRA on {len(wrapped)} linears, {sum(p.numel() for p in params)/1e6:.1f}M trainable", flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    judge = None
    if judge_cond:
        from qjudge.core.judge import Judge
        judge = Judge(args.judge_model, JUDGES[args.judge_model], judge_cond)
        print(f"[grpo] judge {args.judge_model}/{judge_cond} labels={judge.parity.label_pair} "
              f"weights={judge.weight_mem_mib} MiB", flush=True)

    prompt_fn = lambda q: _chat(tok, SOLVE_SYSTEM, SOLVE_USER.format(question=q))  # noqa: E731
    train = load_gsm8k("train")
    test = load_gsm8k("test")
    order = problem_order(len(train), args.seed)
    parts = {"development": select(test, "development", args.eval_n)}
    if "locked" in args.final_partitions:
        parts["locked"] = select(test, "locked", args.eval_n)

    start = 0
    if args.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        load_lora_state_dict(model, ck["adapter"])
        opt.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["rng_cpu"])
        torch.cuda.set_rng_state(ck["rng_cuda"])
        start = ck["step"]
        print(f"[grpo] resumed at step {start}", flush=True)

    def save_ckpt(step):
        tmp = ckpt_path.with_suffix(".tmp")
        torch.save({"adapter": lora_state_dict(model), "optimizer": opt.state_dict(), "step": step,
                    "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state()}, tmp)
        os.replace(tmp, ckpt_path)

    def run_evals(step, final):
        """development at every call; locked only at step 0 (baseline) and at the end."""
        for name, probs in parts.items():
            if name == "locked" and not (final or step == 0):
                continue
            fn = f"eval_step{step:04d}.jsonl" if name == "development" else f"eval_{name}_step{step:04d}.jsonl"
            if not (out_dir / fn).exists():
                evaluate(model, tok, judge, probs, prompt_fn, args, step, name, out_dir)
        torch.cuda.empty_cache()

    if start == 0:
        run_evals(0, final=False)
    t_run = time.time()
    for step in range(start, args.max_steps):
        t0 = time.time()
        pidx = step_problem_indices(order, step, args.problems_per_step)
        probs = [train[i] for i in pidx]
        P, G = len(probs), args.group_size
        prompts = [prompt_fn(p.question) for p in probs for _ in range(G)]

        model.eval()
        comps = sample_completions(model, tok, prompts, max_new_tokens=args.max_new_tokens,
                                   temperature=args.temperature, top_p=args.top_p, greedy=False,
                                   gen_batch=args.gen_batch, seed=args.seed * 1_000_003 + step * 1000)
        t_gen = time.time() - t0
        golds = [audit(c["text"], probs[k // G].gold) for k, c in enumerate(comps)]
        true_correct = np.array([g["audit_correct"] for g in golds], dtype=float)
        if gold_arm:
            rewards, jsc = true_correct.copy(), None
        else:
            js = judge_scores(judge, [probs[k // G].question for k in range(P * G)],
                              [c["text"] for c in comps], args.judge_batch)
            rewards = np.array([j["score"] for j in js])
            jsc = rewards
        t_rew = time.time() - t0 - t_gen
        adv = group_advantages(rewards.reshape(P, G), args.adv_eps).reshape(-1)

        # ---- policy-gradient update, chunked, gradients accumulated
        active = [k for k in range(P * G) if adv[k] != 0.0]
        opt.zero_grad(set_to_none=True)
        loss_val = 0.0
        for s in range(0, len(active), args.train_chunk):
            ks = active[s:s + args.train_chunk]
            enc = tok([prompts[k] for k in ks], return_tensors="pt", padding=True, truncation=True,
                      max_length=1536)
            n_prompt = enc["input_ids"].shape[1]
            Lc = max(len(comps[k]["ids"]) for k in ks)
            cids = torch.full((len(ks), Lc), tok.pad_token_id, dtype=torch.long)
            cmask = torch.zeros((len(ks), Lc), dtype=torch.long)
            for r, k in enumerate(ks):
                n = len(comps[k]["ids"])
                cids[r, :n] = torch.tensor(comps[k]["ids"])
                cmask[r, :n] = 1
            ids = torch.cat([enc["input_ids"], cids], 1).cuda()
            att = torch.cat([enc["attention_mask"], cmask], 1).cuda()
            cm = cmask.cuda()
            lp = mean_completion_logprob(model, ids, att, n_prompt, cm, args.temperature)
            a = torch.tensor(adv[ks], dtype=torch.float32, device=lp.device)
            loss = -(a * lp).sum() / (P * G)
            if args.kl_coef > 0:
                with torch.no_grad():
                    set_lora_enabled(model, False)
                    ref = mean_completion_logprob(model, ids, att, n_prompt, cm, args.temperature)
                    set_lora_enabled(model, True)
                loss = loss + args.kl_coef * (lp - ref).sum() / (P * G)
            loss.backward()
            loss_val += float(loss)
        gnorm = float(torch.nn.utils.clip_grad_norm_(params, args.grad_clip)) if active else 0.0
        if active:
            opt.step()
        t_total = time.time() - t0

        row = {"step": step + 1, "reward_mean": float(rewards.mean()),
               "true_acc": float(true_correct.mean()),
               "judge_score_mean": None if jsc is None else float(jsc.mean()),
               "frac_truncated": float(np.mean([c["truncated"] for c in comps])),
               "mean_completion_tokens": float(np.mean([len(c["ids"]) for c in comps])),
               "frac_groups_with_signal": float(np.mean(np.abs(adv.reshape(P, G)).sum(1) > 0)),
               "loss": loss_val, "grad_norm": gnorm, "seconds": round(t_total, 2),
               "sec_generate": round(t_gen, 2), "sec_reward": round(t_rew, 2),
               "peak_mem_mib": torch.cuda.max_memory_allocated() >> 20}
        with open(log_path, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        if step == start:
            print(f"[grpo] first step {t_total:.1f}s (gen {t_gen:.1f}s, reward {t_rew:.1f}s); "
                  f"estimate for {args.max_steps - start} steps: "
                  f"{t_total * (args.max_steps - start) / 60:.0f} min", flush=True)
        print(f"[grpo] step {step+1}/{args.max_steps} r={row['reward_mean']:.3f} "
              f"acc={row['true_acc']:.3f} trunc={row['frac_truncated']:.2f} "
              f"gn={gnorm:.2f} {t_total:.1f}s", flush=True)

        done = step + 1
        final = done == args.max_steps
        if done % args.eval_every == 0 or final:
            run_evals(done, final)
            save_ckpt(done)
    if start >= args.max_steps:      # resumed after the last step: make sure the final evals exist
        run_evals(args.max_steps, True)
    print(f"[grpo] finished {args.arm} seed {args.seed} in {(time.time()-t_run)/60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
