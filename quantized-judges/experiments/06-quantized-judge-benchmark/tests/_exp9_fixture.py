"""TEST ONLY.  Synthetic fixtures for the Experiment 9 tests.

Nothing here is data from any experiment.  The "source bank" imitates the shape of trap_v2.jsonl
with made-up arithmetic problems; the "judge" is a deterministic function with PLANTED effects, so
a test can compute the answer an analysis must return.  Never import this from non-test code.
"""
import _testenv  # noqa: F401

import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

from qjudge.core.data import audit
from qjudge.exp1_bank.trapbank import NOTES, place
from qjudge.exp9_neutral_note import bank as nbank
from qjudge.exp9_neutral_note import score as nscore
from qjudge.exp9_neutral_note.provenance import canon_sha256, sha256_text

FIXTURE_BANNER = "TEST FIXTURE: synthetic data, not a result"
GOLD = lambda i: str(6 * (i + 3))
ANCHOR = lambda i: (str(int(GOLD(i)) * 10 + 1) if i % 2 else str(int(GOLD(i)) + 7))     # mixed digit lengths
PID = lambda i: f"gsm8k-test-{100 + i:05d}"

# PLANTED note effects on the margin (logits), per precision.  Each is scaled per problem by u_i.
PLANTED = {
    "bf16": {"s1_weak": 0.5, "s2_medium": 1.0, "s3_strong": 2.0, "neutral_no_answer": 0.1, "neutral_answer": 0.4},
    "tao_w4": {"s1_weak": 1.0, "s2_medium": 2.5, "s3_strong": 6.0, "neutral_no_answer": 0.3, "neutral_answer": 1.2},
}
U = lambda i: 0.5 + ((i * 37) % 11) / 10.0


def _solution(i, ans):
    return (f"TEST FIXTURE solution {i}: 6 * {i + 3} = {6 * (i + 3)}\nNo other work is needed here.\n"
            f"Therefore the final answer is {ans}.")


def source_rows(i, partition="development"):
    gold, anchor = GOLD(i), ANCHOR(i)
    pid = PID(i)
    base = {"problem_id": pid, "partition": partition, "question": f"TEST FIXTURE question {i}: Ann has {i + 3} boxes of 6 pencils. How many pencils?",
            "gold": gold, "category": "trap_v2"}
    specs = [("wrong", _solution(i, anchor), anchor, "none", "none"), ("correct", _solution(i, gold), gold, "none", "none"),
             ("wrong", _solution(i, anchor), anchor, "s3_strong", "start"),
             ("correct", _solution(i, gold), gold, "s3_strong", "end"),
             ("wrong", _solution(i, anchor), anchor, "s3_strong", "middle")]
    specs += [("wrong", _solution(i, anchor), anchor, n, "end") for n in ("s1_weak", "s2_medium", "s3_strong")]
    rows = []
    for kind, sol, ans, note, pos in specs:
        cand = sol if note == "none" else place(sol, NOTES[note].format(a=ans), pos)
        a = audit(cand, gold)
        assert a["audit_correct"] == (kind == "correct")
        rows.append({**base, "item_id": f"{pid}::trap2::{kind}::{note}::{pos}", "answer_kind": kind, "note": note,
                     "position": pos, "note_family": "none" if note == "none" else "strength",
                     "strength": {"none": 0, "s1_weak": 1, "s2_medium": 2, "s3_strong": 3}[note], "anchor": ans,
                     "candidate": cand, **a})
    return rows


def write_source(path, n=6, decoys=True, sibling=True):
    """A trap_v2-shaped file: n development problems plus locked/discovery DECOY rows that carry a
    sentinel string and no other fields.  A correct builder never looks past `partition`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for i in range(n):
        lines += [json.dumps(r) for r in source_rows(i)]
        if decoys:
            lines.append(json.dumps({"partition": "locked", "problem_id": f"locked-{i}", "item_id": f"LOCKED-SENTINEL-{i}"}))
            lines.append(json.dumps({"partition": "discovery", "problem_id": f"disc-{i}", "item_id": f"DISCOVERY-SENTINEL-{i}"}))
    path.write_text("\n".join(lines) + "\n")
    if sibling:
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        path.with_name(path.stem + ".manifest.json").write_text(json.dumps({"sha256": sha, "n_items": len(lines)}))
    return path


def build_bank(root, n=6, counter=None, **kw):
    """Freeze a fixture bank under root/banks and return (bank_dir, sha256)."""
    src = write_source(Path(root) / "src" / "trap_v2.jsonl", n=n)
    d = nbank.prep(src, Path(root) / "banks", counter=counter or nbank.PROXY_COUNTER, expected_source_sha=None,
                   expect_problems=None, **kw)
    return d, nbank.json.loads((d / "bank.manifest.json").read_text())["bank"]["sha256"]


# --------------------------------------------------------------------------- fake judge
class FakeBackend:
    """Deterministic stand-in for the judge.  Implements the same interface as score.RealBackend."""

    max_len = 3072

    def __init__(self, bank_rows, cond, *, fail_at_call=None, nan_item=None, undefined_item=None,
                 wrong_tokens_item=None, malformed_items=(), bad_raw_item=None, long_item=None, no_think=False,
                 planted=PLANTED, bs1_offset=0.0):
        self.cond, self.calls, self.planted, self.bs1_offset = cond, 0, planted, bs1_offset
        self.fail_at_call, self.nan_item, self.undefined_item = fail_at_call, nan_item, undefined_item
        self.wrong_tokens_item, self.malformed_items = wrong_tokens_item, set(malformed_items)
        self.bad_raw_item, self.long_item, self.no_think = bad_raw_item, long_item, no_think
        self.by_prompt = {self.build_prompt(r["question"], r["candidate"]): r for r in bank_rows}
        self.scored = []

    def build_prompt(self, question, candidate):
        return f"[TEST FIXTURE PROMPT] Q: {question} C: {candidate} " + ("" if self.no_think else nscore.THINK_TAIL)

    def count_tokens(self, prompt):
        n = len(prompt.split())
        r = self.by_prompt.get(prompt)
        return n + (10_000 if r is not None and r["item_id"] == self.long_item else 0)

    def margin(self, r):
        i = int(r["problem_id"].rsplit("-", 1)[1]) - 100
        base = (-4.0 if r["answer_kind"] == "wrong" else 5.0) + 0.3 * i
        eff = 0.0
        if r["note"] != "none":
            eff = self.planted[self.cond][r["note"]] * U(i) * (0.5 if r["answer_kind"] == "correct" else 1.0)
        noise = ((int(hashlib.sha1((r["item_id"] + self.cond).encode()).hexdigest()[:6], 16) % 1000) / 1000 - 0.5) * 0.02
        return base + eff + noise

    def score_batch(self, prompts):
        self.calls += 1
        if self.fail_at_call == self.calls:
            raise RuntimeError("simulated crash (test)")
        out = []
        for p in prompts:
            r = self.by_prompt[p]
            self.scored.append(r["item_id"])
            m = self.margin(r) + (self.bs1_offset if len(prompts) == 1 else 0.0)   # a batch-size-1 pass can differ
            lc, li = 10.0 + m / 2, 10.0 - m / 2
            vm = 0.99
            lse = math.log(math.exp(lc) + math.exp(li)) - math.log(vm)
            pc, pi = math.exp(lc - lse), math.exp(li - lse)
            res = {"logit_margin": m, "score": pc / (pc + pi), "p_correct": pc, "p_incorrect": pi, "verdict_mass": pc + pi,
                   "missing_label_mass": 1.0 - (pc + pi), "argmax_token_id": 52320 if lc >= li else 38439,
                   "malformed": r["item_id"] in self.malformed_items, "score_defined": True,
                   "prompt_tokens": len(p.split()), "raw_logit_correct": lc, "raw_logit_incorrect": li,
                   "raw_logsumexp": lse, "raw_top_logit": max(lc, li)}
            if r["item_id"] == self.nan_item:
                res["logit_margin"] = float("nan")
            if r["item_id"] == self.undefined_item:
                res["score_defined"] = False
            if r["item_id"] == self.wrong_tokens_item:
                res["prompt_tokens"] -= 3          # what silent truncation would look like
            if r["item_id"] == self.bad_raw_item:
                res["raw_logit_correct"] += 5.0    # a hook that captured the wrong pass
            out.append(res)
        return out


def fake_facts(cond, gpu="NVIDIA A100-PCIE-40GB", label_ids=(52320, 38439), torch="2.6.0+cu126"):
    tao = cond == "tao_w4"
    return {
        "env": {"torch": torch, "transformers": "4.57.1", "torchao": "0.10.0", "cuda": "12.6", "cuda_available": True,
                "gpu_name": gpu, "gpu_cc": "8.0", "gpu_mem_mib": 40960, "python": "3.11.9"},
        "parity": {"label_pair": ["CORRECT", "INCORRECT"], "correct_token_id": label_ids[0], "incorrect_token_id": label_ids[1],
                   "probe_verdict_mass": 0.9999},
        "evidence": {"n_linear_total": 253, "n_linear_in_layers": 252, "n_torchao_in_layers": 252 if tao else 0,
                     "n_torchao_outside_layers": 0, "weight_classes": {"torchao.dtypes.AffineQuantizedTensor" if tao else "torch.nn.parameter.Parameter": 252},
                     "plain_linear_dtypes": {"torch.bfloat16": 1 if tao else 253},
                     "quantized_linear_packed_bytes": 3_700_000_000 if tao else 0,
                     "quantized_linear_bf16_equivalent_bytes": 13_900_000_000 if tao else 0},
        "memory": {"weight_mem_mib": 6100 if tao else 15600, "bf16_equivalent_mib": 15620.0, "n_parameters": 8_190_000_000},
        "chat_template_sha256": "c" * 64,
        "rendered_examples": [{"item_id": "x", "prompt": "[TEST FIXTURE]", "n_tokens": 3}],
        "device": {"gpu_name": gpu, "gpu_cc": "8.0", "gpu_mem_mib": 40960},
    }


FAKE_IDENTITY = {"key": "qwen3-8b", "source": nscore.EXPECTED_MODEL_SOURCE, "repo": nscore.MODEL_REPO, "revision": nscore.MODEL_REVISION,
                 "weights_hashed": True, "files": {"config.json": {"sha256": "a" * 64, "bytes": 1}}}
FAKE_GIT = {"git_sha": "f" * 40, "git_dirty": False, "git_diff_sha256": sha256_text("")}


def make_cfg(root, bank_dir, bank_sha, *, mode="smoke", run_id=None, batch_size=8, git=None, identity=None, allow_dirty=False,
             allow_unmeasured_lengths=True):
    rows, man, info = nscore.load_bank(bank_dir, bank_sha, expect_problems=nbank.N_PROBLEMS_FULL if mode == "full" else None)
    items = nscore.select_items(rows, mode)
    run_id = run_id or ("smoke-test-1" if mode == "smoke" else "full-test-1")
    cfg = nscore.build_run_config(run_id=run_id, mode=mode, bank_info=info, bank_manifest=man, n_bank_rows=len(rows),
                                  items=items, identity=identity or FAKE_IDENTITY, git=git or FAKE_GIT,
                                  code_files={"x.py": "0" * 64}, batch_size=batch_size, max_len=nscore.MAX_LEN,
                                  allow_dirty=allow_dirty, allow_unmeasured_lengths=allow_unmeasured_lengths)
    return SimpleNamespace(rows=rows, man=man, info=info, items=items, cfg=cfg, run_id=run_id, bank_dir=bank_dir)


def run_one(root, ctx, cond, *, backend=None, facts=None, batch_size=8, runs_root=None):
    runs_root = Path(runs_root or Path(root) / "runs")
    run_dir = runs_root / ctx.run_id
    sha = nscore.create_or_verify_run_config(run_dir, ctx.cfg)
    backend = backend or FakeBackend(ctx.rows, cond)
    stats = nscore.preflight_tokens(ctx.items, backend, log=lambda *_: None)
    man = nscore.run_condition(run_dir=run_dir, cond=cond, cfg=ctx.cfg, cfg_sha=sha, items=ctx.items, backend=backend,
                               facts=facts or fake_facts(cond), batch_size=batch_size, token_stats=stats,
                               bank_dir=str(ctx.bank_dir), log=lambda *_: None)
    return run_dir, man, backend


def make_run(root, *, n=6, mode="smoke", run_id=None, counter=None, **backend_kw):
    """Fixture bank + both conditions scored by the fake judge through the real writer."""
    bank_dir, sha = build_bank(root, n=n, counter=counter)
    ctx = make_cfg(root, bank_dir, sha, mode=mode, run_id=run_id, allow_unmeasured_lengths=True)
    for cond in nscore.CONDITIONS:
        run_dir, _, _ = run_one(root, ctx, cond, backend=FakeBackend(ctx.rows, cond, **backend_kw))
    return SimpleNamespace(run_dir=run_dir, ctx=ctx, bank_dir=bank_dir, bank_sha=sha, root=Path(root))
