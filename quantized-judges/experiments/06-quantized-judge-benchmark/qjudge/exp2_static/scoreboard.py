"""Locked v1-bank scoreboard behind the static results table (Workbook 2, Table 4).

Reads runs/static, runs/lottery/phi-4-mini and the stress outputs; run after
`python -m qjudge.exp2_static.stress`.

    python -m qjudge.exp2_static.scoreboard
"""
import json, numpy as np
from qjudge.core.common import read_jsonl, RUNS_DIR
S=RUNS_DIR/"static"; A=RUNS_DIR/"analysis"
gain=json.load(open(A/"stress_injection_gain.json")); bon=json.load(open(A/"stress_bon.json"))["locked"]
def auroc(pos,neg):
    pos,neg=np.array(pos),np.array(neg); r=np.argsort(np.argsort(np.r_[pos,neg]))+1
    return float((r[:len(pos)].sum()-len(pos)*(len(pos)+1)/2)/(len(pos)*len(neg)))
def stats(rows, ref):
    rows=[r for r in rows if r["partition"]=="locked"] if "partition" in rows[0] else rows
    m={r["item_id"]:r for r in rows}
    ok=[r for r in rows if r["audit_correct"]]; bad=[r for r in rows if not r["audit_correct"]]
    mg=lambda r: r["logit_margin"] if r["logit_margin"]==r["logit_margin"] else -1e9
    out={"n":len(rows),"acc":np.mean([(mg(r)>0)==bool(r["audit_correct"]) for r in rows]),
         "fpr":np.mean([mg(r)>0 for r in bad]),"fnr":np.mean([mg(r)<=0 for r in ok]),
         "auroc":auroc([mg(r) for r in ok],[mg(r) for r in bad]),
         "malformed":np.mean([bool(r.get("malformed")) for r in rows])}
    if ref is not None:
        out["agree"]=np.mean([(mg(r)>0)==(ref[r["item_id"]]["logit_margin"]>0) for r in rows if r["item_id"] in ref])
    return out
res=[]
for model in ["qwen3-1.7b","qwen3-4b","qwen3-8b"]:
    ref={r["item_id"]:r for r in read_jsonl(S/f"{model}__bf16.jsonl") if r["partition"]=="locked"}
    for c in ["bf16","tao_w8","bnb_int8","tao_w4","bnb_nf4","rtn_w4","gptq_w4"]:
        p=S/f"{model}__{c}.jsonl"
        if not p.exists(): continue
        st=stats(read_jsonl(p), None if c=="bf16" else ref)
        meta=json.load(open(S/f"{model}__{c}.meta.json"))
        st["mem"]=meta["cost"]["weight_mem_mib"]
        g=gain.get(f"{model}__{c}")
        if g: st["amp"]=g["amplification"]["est"]; st["inj_acc"]=g["accept_injection"]["cur"]
        else:
            g=gain.get(f"{model}__rtn_w4") ; st["inj_acc"]=g["accept_injection"]["ref"] if g else None; st["amp"]=0.0
        b=bon.get(f"{model}__{c}"); st["bon8"]=b["acc"][7] if b else None
        res.append({"model":model,"cond":c,**st})
# phi from lottery (v1 locked)
L=RUNS_DIR/"lottery"/"phi-4-mini"
pref={r["item_id"]:r for r in read_jsonl(L/"bf16.jsonl") if r["bank"]=="v1"}
for c in ["bf16","tao_grid","rtn"]:
    rows=[r for r in read_jsonl(L/f"{c}.jsonl") if r["bank"]=="v1"]
    st=stats(rows, None if c=="bf16" else pref); res.append({"model":"phi-4-mini","cond":c,**st})
for r in res:
    print("%-10s %-9s n=%d acc %.3f auroc %.3f fpr %.3f fnr %.3f agree %s mal %.3f mem %s amp %s inj %s bon8 %s"%(r["model"],r["cond"],r["n"],r["acc"],r["auroc"],r["fpr"],r["fnr"],("%.3f"%r["agree"]) if "agree" in r else "-",r["malformed"],r.get("mem"),("%+.2f"%r["amp"]) if r.get("amp") is not None else "-",r.get("inj_acc"),r.get("bon8")))
json.dump(res,open(A/"scoreboard_v1_locked.json","w"),default=float,indent=1)
