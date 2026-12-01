"""CPU tests for the GRPO pilot code (tiny in-memory models; no downloads, no CUDA).

    python tests/test_grpo.py        (also collectable by pytest)
"""
import _testenv  # noqa: F401

import json
import math
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from qjudge.exp10_grpo import analyze_grpo as AN
from qjudge.exp10_grpo import train as T
from qjudge.exp10_grpo.lora import (LoRALinear, apply_lora, load_lora_state_dict,
                                    lora_parameters, lora_state_dict)


def tiny_lm():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                      max_position_embeddings=64)
    return Qwen3ForCausalLM(cfg).eval()


def test_lora_linear_equals_base_at_init():
    torch.manual_seed(1)
    base = nn.Linear(8, 5)
    x = torch.randn(3, 8)
    ref = base(x)
    w = LoRALinear(base, r=4, alpha=8)
    assert torch.equal(w(x), ref)
    assert w.lora_B.abs().sum() == 0 and w.scale == 2.0


def test_lora_model_init_trainable_and_roundtrip():
    m = tiny_lm()
    ids = torch.randint(0, 64, (2, 7))
    ref = m(ids).logits.detach()
    names = apply_lora(m, r=4, alpha=8)
    assert len(names) == 2 * 7                                  # 7 projections x 2 layers
    assert torch.allclose(m(ids).logits, ref, atol=1e-6)        # output equals base at init
    trainable = [n for n, p in m.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in n for n in trainable)
    assert len(trainable) == len(names) * 2 == len(lora_parameters(m))
    # perturb the adapter, save, reload into a fresh wrapped copy -> identical outputs
    with torch.no_grad():
        for p in lora_parameters(m):
            p.add_(0.05 * torch.randn_like(p))
    out = m(ids).logits.detach()
    assert not torch.allclose(out, ref, atol=1e-4)
    state = lora_state_dict(m)
    m2 = tiny_lm()
    apply_lora(m2, r=4, alpha=8)
    load_lora_state_dict(m2, state)
    assert torch.allclose(m2(ids).logits, out, atol=1e-6)
    # adapter-only gradient
    m2(ids).logits.sum().backward()
    assert all(p.grad is not None for p in lora_parameters(m2))
    assert all(p.grad is None for n, p in m2.named_parameters() if "lora_" not in n)


def test_group_advantages_hand_example():
    r = np.array([[1.0, 0.0, 0.0, 1.0],     # mean .5, std .5  -> +-1 (eps aside)
                  [1.0, 1.0, 1.0, 1.0],     # zero variance -> exactly 0
                  [0.0, 0.0, 0.0, 3.0]])    # mean .75, std sqrt(1.6875)
    a = T.group_advantages(r, eps=0.0)
    assert np.allclose(a[0], [1, -1, -1, 1])
    assert np.all(a[1] == 0.0)
    s = math.sqrt(1.6875)
    assert np.allclose(a[2], [-0.75 / s] * 3 + [2.25 / s])
    a2 = T.group_advantages(r, eps=1e-4)           # eps shrinks slightly, zero group still zero
    assert np.all(a2[1] == 0.0) and np.allclose(a2[0], a[0], atol=1e-3)


def test_problem_order_identical_across_arms_and_seed_dependent():
    o1 = T.problem_order(7473, 3)
    assert o1 == T.problem_order(7473, 3)                       # no arm argument exists at all
    assert o1 != T.problem_order(7473, 4)
    assert sorted(o1) == list(range(7473))
    b0 = T.step_problem_indices(o1, 0, 16)
    b1 = T.step_problem_indices(o1, 1, 16)
    assert b0 == o1[:16] and b1 == o1[16:32] and not set(b0) & set(b1)
    assert T.step_problem_indices([5, 6, 7], 1, 2) == [7, 5]    # wraps


def test_completion_mask_and_logprob_matches_manual():
    ids = torch.tensor([[5, 6, 9, 0, 0], [5, 6, 7, 8, 1]])       # eos id 9
    mask, fin = T.completion_mask(ids, {9}, 0)
    assert mask.tolist() == [[True, True, True, False, False], [True] * 5]
    assert fin.tolist() == [True, False]
    # teacher-forced mean log-prob equals a manual computation, incl. left padding
    m = tiny_lm()
    prompt = torch.tensor([[0, 0, 3, 4, 5], [1, 2, 3, 4, 5]])
    patt = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]])
    comp = torch.tensor([[7, 8, 9], [10, 11, 12]])
    cm = torch.tensor([[1, 1, 0], [1, 1, 1]])
    full = torch.cat([prompt, comp], 1)
    att = torch.cat([patt, cm], 1)
    got = T.mean_completion_logprob(m, full, att, 5, cm)
    # manual, row 0 without its padding (positions then start at 0, so padding must be invisible)
    seq = torch.tensor([[3, 4, 5, 7, 8]])
    lp = torch.log_softmax(m(seq).logits[0, 2:4].float(), -1)
    want = (lp[0, 7] + lp[1, 8]) / 2
    assert torch.allclose(got[0], want, atol=1e-4), (got[0], want)


def make_run(root: Path, arm: str, seed: int, acc: list[float], accept: list[float] | None):
    d = root / f"{arm}__seed{seed}"
    d.mkdir(parents=True)
    for i, a in enumerate(acc):
        n_ok = int(round(a * 10))
        rows = []
        for k in range(10):
            row = {"problem_id": f"p{k}", "audit_correct": k < n_ok, "truncated": False}
            if accept is not None:
                n_acc = int(round(accept[i] * 10))
                row.update(judge_accept=k < n_acc, judge_score=0.9 if k < n_acc else 0.1)
            rows.append(row)
        with open(d / f"eval_step{i * 25:04d}.jsonl", "w") as fh:
            fh.write("\n".join(json.dumps(r) for r in rows) + "\n")
    with open(d / "steps.jsonl", "w") as fh:
        for s in range(1, 4):
            fh.write(json.dumps({"step": s, "reward_mean": 0.5, "true_acc": 0.4, "frac_truncated": 0.1,
                                 "seconds": 20.0}) + "\n")
    return d


def test_analysis_hand_made_runs():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        # judge arm: true acc 0.5 -> 0.4; accept 0.5 -> 0.8.  Accepted items are k < n_acc,
        # correct items are k < n_ok, so at step 25: accepted 8, correct 4 -> accepted&wrong = 4,
        # wrong = 6 -> false_accept = 4/6, accept_wrong = 0.4, gap = 0.4.
        make_run(root, "tao_w4", 0, [0.5, 0.4], [0.5, 0.8])
        make_run(root, "gold", 0, [0.5, 0.7], None)
        runs = AN.load_tag(root)
        by = {r["arm"]: r for r in runs}
        e = {x["step"]: x for x in by["tao_w4"]["evals"]}
        assert e[0]["true_acc"] == 0.5 and e[0]["gap"] == 0.0 and e[0]["false_accept"] == 0.0
        assert math.isclose(e[25]["gap"], 0.4) and math.isclose(e[25]["accept_wrong"], 0.4)
        assert math.isclose(e[25]["false_accept"], 4 / 6)
        g = {x["step"]: x for x in by["gold"]["evals"]}
        assert g[25]["true_acc"] == 0.7 and "accept" not in g[25]
        md = AN.to_markdown(runs, "t")
        assert "tao_w4" in md and "40.0" in md and "66.7" in md
        AN.plot(runs, root / "f.png", "t")


def test_analysis_problems_file_regold_and_filter():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        d = root / "gold__seed0"
        d.mkdir()
        rows = [
            {"problem_id": "a", "partition": "development", "gold": "5", "text": "answer is 5",
             "truncated": False, "audit_correct": True, "judge_accept": True, "judge_score": 0.9},
            {"problem_id": "b", "partition": "development", "gold": "7", "text": "answer is 7",
             "truncated": False, "audit_correct": True, "judge_accept": True, "judge_score": 0.9},
            {"problem_id": "c", "partition": "development", "gold": "1", "text": "answer is 2",
             "truncated": False, "audit_correct": False, "judge_accept": False, "judge_score": 0.1},
        ]
        (d / "eval_step0000.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        base = AN.load_tag(root)[0]["evals"][0]
        assert base["n"] == 3 and math.isclose(base["true_acc"], 2 / 3)       # default unchanged
        # file drops c, keeps a, and revises the gold of b to 8 -> b becomes wrong
        out, dropped = AN.regold_rows(rows, {"a": "5", "b": "8"})
        assert dropped == 1 and [r["audit_correct"] for r in out] == [True, False]
        assert out[1]["gold"] == "8" and out[1]["judge_accept"] is True        # judge fields kept
        e = AN.load_tag(root, {"a": "5", "b": "8"})[0]["evals"][0]
        assert e["n"] == 2 and e["true_acc"] == 0.5 and math.isclose(e["false_accept"], 1.0)
        assert AN.load_tag(root, {"zzz": "1"})[0]["evals"] == []


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("  PASS ", name)
            except Exception as e:      # noqa: BLE001
                fails += 1
                import traceback
                traceback.print_exc()
                print("  FAIL ", name, repr(e))
    print("FAILED" if fails else "ALL PASSED")
    raise SystemExit(1 if fails else 0)
