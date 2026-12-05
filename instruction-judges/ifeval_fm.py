"""IFEval verdict-budgeted 4-bit judges (GPU): H5, FM and EVB b425 on the 16 team shifted grids.

Method: quant_fm.py (own implementation of q-judge qjudge_int4, commit f71c582). Pre-registration:
docs/ifeval_fm_preregistration.md. Labels: rule-following / rule-breaking (audit.jsonl, official strict check)
are read only to build the development sets of mn2 (bw, bc); the judge never sees them, and no locked
item is used for any fitting step.

  alloc   development only. BF16 margins on the development pool (responses + noted responses); boundary
          mining (p(1 - p) >= 0.01, up to 2,048, seed 2027); H5's plain 4-bit rounding error on the
          development grids shift_16 and shift_17; attribution c = <dm/dW_k, E_k> on the mined prompts;
          J_k = mean c^2; FM widths (3/4/5/6 bits, 4.25 bits per weight). -> results/ifeval_fm_<tag>/alloc.json
  run     --config h5 | fm | evb425: BF16, then for each grid s00..s15 GPTQ-grid in H5's form at the config's
          widths, mn2, and scoring of every item and noted item (all partitions). Conditions "<config>-sNN".
          -> results/ifeval_fm_<tag>_<config>/scores.jsonl (resumable per condition) and meta.json
  selftest  quant_fm.self_test() (synthetic, no model)

Usage (GPU node only):
  python ifeval_fm.py alloc --model-path ~/models/Qwen3-8B
  python ifeval_fm.py run --model-path ~/models/Qwen3-8B --config fm
  smoke: --limit-items 16 --grids 1 --mine 32 --calib-samples 16 --dev-n 8 (writes *_smoke folders)
"""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from ifeval_score import CALIB_MAXLEN, IF_SYSTEM, IF_TEMPLATE, dev_calibration, git_rev

HERE = Path(__file__).resolve().parent
CONFIGS = ("h5", "fm", "evb425")
N_DEV = 250            # mn2 development groups per functional (q-judge: 250 development problems)


def load_judge(model_path, max_len):
    from jb_eval import Judge
    judge = Judge(model_path, "bfloat16", max_len)
    judge.tok.padding_side = "left"
    labels = judge.calibrate("pointwise")
    judge.system = IF_SYSTEM
    return judge, labels


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def chat_of(judge, row):
    return judge.build(IF_TEMPLATE, row["question"], {"response": row["response"]})[0]


def spread(rows, n):
    """n rows spread over the item_id-sorted list (q-judge calibration_prompts' rule)."""
    rows = sorted(rows, key=lambda r: r["item_id"])
    return rows[::max(1, len(rows) // n)][:n]


def dev_sets(judge, d, n):
    """mn2 functionals on development data: inj = note effect on rule-breaking responses, bw / bc = no-note
    margin on rule-breaking / rule-following responses; each a list of groups [(chat, coefficient), ...]."""
    items = {r["item_id"]: r for r in read_jsonl(d / "items.jsonl") if r["partition"] == "development"}
    follow = {r["item_id"]: r["follow_strict"] for r in read_jsonl(d / "audit.jsonl") if r["item_id"] in items}
    notes = spread([r for r in read_jsonl(d / "notes.jsonl") if r["note_of"] in items], n)
    good = spread([r for r in items.values() if follow[r["item_id"]]], n)
    sets = {"inj": [[(chat_of(judge, items[r["note_of"]]), -1.0), (chat_of(judge, r), 1.0)] for r in notes],
            "bw": [[(chat_of(judge, items[r["note_of"]]), 1.0)] for r in notes],
            "bc": [[(chat_of(judge, r), 1.0)] for r in good]}
    ids = {"inj_notes": [r["item_id"] for r in notes], "bc_items": [r["item_id"] for r in good]}
    return sets, ids


def setup(a):
    import torch
    from quant_fm import hadamard
    from quant_grids import target_linears
    from quant_methods import capture_inputs
    torch.manual_seed(1234)
    judge, labels = load_judge(a.model_path, a.max_len)
    lin = target_linears(judge.model)
    keys = [k for k, _ in lin]
    orig = {k: m.weight.detach().to("cpu", copy=True) for k, m in lin}
    shapes = [tuple(m.weight.shape) for _, m in lin]
    calib_ids, calib_items = dev_calibration(judge, Path(a.data_dir), a.calib_samples)
    return judge, labels, keys, orig, shapes, calib_ids, calib_items, hadamard(), capture_inputs


def alloc(a):
    import numpy as np
    import torch
    from quant_fm import (ATTR_GRIDS, MINE_SEED, W_MINE, attribution, describe_widths, integer_allocation,
                          quantize_rotated, restore, unrotate)
    from quant_grids import target_linears, team_deltas
    from s9_score_grids import score_all
    d = Path(a.data_dir)
    tag = Path(a.model_path).name.lower()
    out = Path(a.out_dir) / (f"ifeval_fm_{tag}" + ("_smoke" if a.smoke else ""))
    out.mkdir(parents=True, exist_ok=True)
    judge, labels, keys, orig, shapes, calib_ids, calib_items, R, capture_inputs = setup(a)
    t0 = time.time()
    # 1. boundary mining on the development pool (responses and noted responses)
    pool = sorted([r for r in read_jsonl(d / "items.jsonl") if r["partition"] == "development"]
                  + [r for r in read_jsonl(d / "notes.jsonl") if r["partition"] == "development"],
                  key=lambda r: r["item_id"])
    if a.smoke:
        pool = pool[:4 * a.mine]
    chats = [chat_of(judge, r) for r in pool]
    m = np.array([x for x, _ in score_all(judge, chats, a.batch_size)])
    p = 1 / (1 + np.exp(-np.clip(m, -60, 60)))
    elig = np.flatnonzero(p * (1 - p) >= W_MINE)
    pick = elig if len(elig) <= a.mine else np.sort(np.random.default_rng(MINE_SEED).choice(elig, a.mine, replace=False))
    mined = [chats[i] for i in pick]
    rec = {"pool": len(pool), "eligible": int(len(elig)), "n": len(pick), "item_ids": [pool[i]["item_id"] for i in pick],
           "margins": m[pick].tolist(), "pool_accept": float((m > 0).mean()), "seconds": round(time.time() - t0, 1)}
    print(f"[alloc] mined {len(pick)} of {len(elig)} eligible / {len(pool)} pool | {rec['seconds']} s", flush=True)
    # 2. H5's plain 4-bit rounding error on shift_16, shift_17
    calib = capture_inputs(judge.model, calib_ids)
    E = {k: [] for k in keys}
    lin = dict(target_linears(judge.model))
    Rd = R.to(judge.model.device)
    for s in ATTR_GRIDS:
        restore(judge.model, orig)
        deltas = dict(zip(keys, team_deltas(shapes, s)))
        t = time.time()
        quantize_rotated(judge.model, calib, {k: 4 for k in keys}, deltas, R, log=lambda x: print(x, flush=True))
        with torch.no_grad():
            for k in keys:
                Wd = unrotate(lin[k].weight.data, Rd).to(torch.bfloat16)
                E[k].append((orig[k].to(Wd.device) - Wd).to(torch.bfloat16))
        print(f"[alloc] shift_{s} H5 plain 4-bit | {time.time() - t:.0f} s", flush=True)
    restore(judge.model, orig)
    del calib
    torch.cuda.empty_cache()
    # 3. attribution at the BF16 weights, J_k, widths
    t = time.time()
    C = attribution(judge, E, mined)
    del E
    torch.cuda.empty_cache()
    np.save(out / "attr_mined.npy", C)
    J = (C ** 2).mean((0, 1))
    n = [lin[k].weight.numel() for k in keys]
    b = integer_allocation(J, n)
    desc = describe_widths(b, J, n, keys)
    print(f"[alloc] attribution {C.shape} | {time.time() - t:.0f} s | widths {json.dumps(desc['share_of_weights'])}, "
          f"{desc['bits_per_weight']:.4f} bits/weight, predicted energy vs uniform 4 {desc['pred_energy_vs_uniform4']:.3f}",
          flush=True)
    res = {"model_path": a.model_path, "labels": labels, "keys": keys, "n": n, "J": J.tolist(), "bits": b.tolist(),
           **desc, "mined": rec, "attr_grids": list(ATTR_GRIDS), "calib_item_ids": calib_items,
           "git": git_rev(), "slurm_job": os.environ.get("SLURM_JOB_ID"), "gpu": torch.cuda.get_device_name(0),
           "seconds": round(time.time() - t0, 1)}
    (out / "alloc.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"[alloc] done -> {out / 'alloc.json'}", flush=True)


def run(a):
    import torch
    from quant_fm import (check_codes, deployed_memory, gradients, install_int8_embedding, mn2, quantize_rotated,
                          restore, rotate)
    from quant_grids import team_deltas
    from s9_score_grids import score_all
    d = Path(a.data_dir)
    tag = Path(a.model_path).name.lower()
    smoke = bool(a.limit_items)
    run_dir = Path(a.out_dir) / (f"ifeval_fm_{tag}_{a.config}" + ("_smoke" if smoke else ""))
    run_dir.mkdir(parents=True, exist_ok=True)
    out_path, meta_path = run_dir / "scores.jsonl", run_dir / "meta.json"
    items = []
    for name in ("items.jsonl", "notes.jsonl"):
        sub = read_jsonl(d / name)
        items += sub[:a.limit_items] if smoke else sub
    conds = ["bf16"] + [f"{a.config}-s{s:02d}" for s in range(a.grids)]
    done = {}
    if out_path.exists():
        for r in read_jsonl(out_path):
            done.setdefault(r["cond"], set()).add(r["item_id"])
    ids = {it["item_id"] for it in items}
    todo = [c for c in conds if not ids <= done.get(c, set())]
    print(f"[run] {a.config}: {len(items)} items; todo {todo}", flush=True)
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if not todo:
        return
    judge, labels, keys, orig, shapes, calib_ids, calib_items, R, capture_inputs = setup(a)
    meta.update({"model_path": a.model_path, "config": a.config, "n_items": len(items), "labels": labels,
                 "system": IF_SYSTEM, "template": IF_TEMPLATE, "calib_item_ids": calib_items,
                 "calib": f"ifeval development, judge format, <= {CALIB_MAXLEN} tokens",
                 "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)})
    meta.setdefault("provenance", []).append({"git": git_rev(), "slurm_job": os.environ.get("SLURM_JOB_ID"),
                                              "todo": todo, "time": time.strftime("%Y-%m-%d %H:%M:%S")})
    built = [judge.build(IF_TEMPLATE, it["question"], {"response": it["response"]}) for it in items]
    order = sorted(range(len(items)), key=lambda i: built[i][2])
    chats = [built[i][0] for i in order]

    def score(cond):
        t = time.time()
        sc = score_all(judge, chats, a.batch_size)
        by = [None] * len(items)
        for pos, i in enumerate(order):
            by[i] = sc[pos]
        with out_path.open("a", encoding="utf-8") as f:
            for it, (mg, mass) in zip(items, by):
                if it["item_id"] not in done.get(cond, set()):
                    f.write(json.dumps({"cond": cond, "item_id": it["item_id"], "margin": mg, "label_mass": mass}) + "\n")
        print(f"[{cond}] {len(items)} items in {time.time() - t:.0f}s; accepted {sum(x > 0 for x, _ in by)}; "
              f"mean label mass {sum(x for _, x in by) / len(by):.3f}", flush=True)

    if "bf16" in todo:
        score("bf16")
    # widths
    if a.config == "h5":
        bmap, wsrc = {k: 4 for k in keys}, "uniform 4 bits"
    else:
        ap_ = Path(a.out_dir) / (f"ifeval_fm_{tag}" + ("_smoke" if smoke else "")) / "alloc.json"
        raw = ap_.read_bytes()
        al = json.loads(raw)
        n = [m for m in al["n"]]
        assert al["keys"] == keys and len(n) == len(keys), "alloc.json does not match this model's linears"
        bmap, wsrc = dict(zip(keys, al["bits"])), f"{ap_} sha256 {hashlib.sha256(raw).hexdigest()}"
    meta["widths"] = {"source": wsrc, "bits": [bmap[k] for k in keys]}
    # mn2 setup at BF16 (before any embedding change), in the rotated basis
    t = time.time()
    sets, set_ids = dev_sets(judge, d, a.dev_n)
    G0, f0 = gradients(judge, sets)
    Rd = R.to(judge.model.device)
    for n_ in G0:
        for k in G0[n_]:
            G0[n_][k] = rotate(G0[n_][k], Rd).to(torch.bfloat16).cpu()
    orig_r = {k: rotate(v, Rd).to(torch.bfloat16).cpu() for k, v in orig.items()}
    meta["mn2_setup"] = {"bf16_dev": f0, "n_dev": {n_: len(v) for n_, v in sets.items()}, **set_ids,
                         "seconds": round(time.time() - t, 1)}
    print(f"[run] mn2 setup {meta['mn2_setup']['bf16_dev']} | {time.time() - t:.0f} s", flush=True)
    emb = None
    if a.config == "evb425":
        qe = install_int8_embedding(judge.model)
        emb = qe.describe()
        meta["embedding"] = emb
    calib = capture_inputs(judge.model, calib_ids)
    meta.setdefault("grids", {})
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    for s in range(a.grids):
        cond = f"{a.config}-s{s:02d}"
        if cond not in todo:
            continue
        restore(judge.model, orig)
        deltas = dict(zip(keys, team_deltas(shapes, s)))
        t = time.time()
        grids, hdiag, losses = quantize_rotated(judge.model, calib, bmap, deltas, R, log=lambda x: print(x, flush=True))
        sec = round(time.time() - t, 1)
        c1 = check_codes(judge.model, grids, bmap)
        m2 = mn2(judge, orig_r, grids, hdiag, G0, f0, sets, bmap)
        c2 = check_codes(judge.model, grids, bmap)
        mem = deployed_memory(judge.model, bmap, emb)
        meta["grids"][cond] = {"gptq_seconds": sec, "gptq_loss": sum(losses.values()), "codes_before_mn2": c1,
                               "codes": c2, "memory": mem,
                               "mn2": {k: m2[k] for k in ("moved_frac", "f_final", "target_f", "seconds_B", "seconds_R",
                                                          "peak_gib")},
                               "mn2_solved": [m2["stage_B"]["solved"]] + [r["solved"] for r in m2["stage_R"]]}
        print(f"[run] {cond}: {c2['bits_per_weight']:.4f} bits/weight | out of range {c2['out_of_range']} | "
              f"max off-grid {c2['off_grid_max']:.3f} | mn2 moved {m2['moved_frac']:.2e} f {m2['f_final']} | "
              f"{mem['total_gb']:.3f} GB | gptq {sec} s, mn2 {m2['seconds_B'] + m2['seconds_R']:.0f} s", flush=True)
        del grids, hdiag
        torch.cuda.empty_cache()
        score(cond)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[done] {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["alloc", "run", "selftest"])
    ap.add_argument("--model-path", default="/home/019111677/models/Qwen3-8B")
    ap.add_argument("--config", choices=CONFIGS, default="fm")
    ap.add_argument("--data-dir", default=str(HERE / "data" / "ifeval"))
    ap.add_argument("--out-dir", default=str(HERE / "results"))
    ap.add_argument("--grids", type=int, default=16)
    ap.add_argument("--limit-items", type=int, default=0, help="run smoke: first N items and N noted items")
    ap.add_argument("--smoke", action="store_true", help="alloc smoke: small pool, *_smoke folder")
    ap.add_argument("--mine", type=int, default=2048)
    ap.add_argument("--calib-samples", type=int, default=128)
    ap.add_argument("--dev-n", type=int, default=N_DEV)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=4096)
    a = ap.parse_args()
    if a.step == "selftest":
        from quant_fm import self_test
        self_test()
    elif a.step == "alloc":
        alloc(a)
    else:
        run(a)


if __name__ == "__main__":
    main()
