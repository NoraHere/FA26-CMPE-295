"""CPU-only: torchao int4 (tinygemm qparams via Int4CPULayout) vs simquant RTN vs GPTQ, per Linear, Qwen3-8B."""
import json, torch, torch.nn as nn, time, sys
from safetensors import safe_open
from pathlib import Path
from torchao.quantization import quantize_, Int4WeightOnlyConfig
from torchao.dtypes import Int4CPULayout
from qjudge.core.common import MODELS_DIR, RUNS_DIR
from qjudge.core.simquant import rtn
torch.set_grad_enabled(False)
R=MODELS_DIR
B=R/"base/Qwen3-8B"; RT=R/"quantized/qwen3-8b__rtn_w4"; GP=R/"quantized/qwen3-8b__gptq_w4"
class Store:
    def __init__(s,root):
        s.root=root; s.idx=json.load(open(root/"model.safetensors.index.json"))["weight_map"]; s.h={}
    def __call__(s,n):
        f=s.idx[n]
        if f not in s.h: s.h[f]=safe_open(s.root/f,"pt")
        return s.h[f].get_tensor(n)
b,rt,gp=Store(B),Store(RT),Store(GP)
lm=b("lm_head.weight").float(); g=b("model.norm.weight").float()
u=(lm[52320]-lm[38439])*g; u=u/u.norm()           # verdict write direction in the residual (pre-norm)
del lm
G=128
def tao(W):
    lin=nn.Linear(W.shape[1],W.shape[0],bias=False,dtype=torch.bfloat16); lin.weight.data=W.clone()
    quantize_(lin, Int4WeightOnlyConfig(group_size=G, layout=Int4CPULayout()))
    return lin.weight.dequantize().float()
rows=[]
mods=["self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","self_attn.o_proj","mlp.gate_proj","mlp.up_proj","mlp.down_proj"]
t0=time.time()
for l in range(36):
    for m in mods:
        n=f"model.layers.{l}.{m}.weight"
        W=b(n); Wf=W.float()
        Et=tao(W)-Wf; Er=rt(n).float()-Wf; Eg=gp(n).float()-Wf
        Er_cpu=rtn(W,4).to(torch.bfloat16).float()-Wf
        Wg=Wf.view(Wf.shape[0],-1,G)
        lo,hi=Wg.amin(-1),Wg.amax(-1)
        nostraddle=((lo>0)|(hi<0)).float().mean().item()
        step_rtn=(hi.clamp(min=0)-lo.clamp(max=0))/15; step_tao=(hi-lo)/15
        nrm=Wf.norm()
        r={"layer":l,"mod":m,
           "rel_tao":(Et.norm()/nrm).item(),"rel_rtn":(Er.norm()/nrm).item(),"rel_gptq":(Eg.norm()/nrm).item(),
           "rel_tao_vs_rtn":((Et-Er).norm()/nrm).item(),
           "cos_tao_rtn":(torch.dot(Et.flatten(),Er.flatten())/(Et.norm()*Er.norm())).item(),
           "rtn_ckpt_mismatch":(Er_cpu!=Er).float().mean().item(),
           "groups_not_straddling0":nostraddle,"step_ratio_rtn_over_tao":(step_rtn/step_tao.clamp(min=1e-12)).mean().item(),
           "groupbias_tao":(Et.view_as(Wg).mean(-1).norm()/nrm).item(),"groupbias_rtn":(Er.view_as(Wg).mean(-1).norm()/nrm).item(),
           "mean_err_tao":Et.mean().item(),"mean_err_rtn":Er.mean().item()}
        if m in ("self_attn.o_proj","mlp.down_proj"):
            w=u@Wf; et,er,eg=u@Et,u@Er,u@Eg
            r.update(verdict_rel_tao=(et.norm()/w.norm()).item(),verdict_rel_rtn=(er.norm()/w.norm()).item(),
                     verdict_rel_gptq=(eg.norm()/w.norm()).item(),
                     verdict_cos_tao_rtn=(torch.dot(et,er)/(et.norm()*er.norm())).item(),
                     verdict_cos_tao_W=(torch.dot(et,w)/(et.norm()*w.norm())).item(),
                     verdict_cos_rtn_W=(torch.dot(er,w)/(er.norm()*w.norm())).item())
        rows.append(r)
    print(f"layer {l} done {time.time()-t0:.0f}s",flush=True)
json.dump(rows,open(RUNS_DIR/"analysis"/"taodiff_sweep_qwen3-8b.json","w"))
