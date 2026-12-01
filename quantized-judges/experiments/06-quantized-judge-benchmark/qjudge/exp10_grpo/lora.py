"""Minimal LoRA (peft is not installed on the cluster, and nothing may be installed).

LoRALinear wraps a frozen nn.Linear: y = W x + (alpha/r) * B(A(x)).  A is Kaiming-uniform,
B is zero, so the wrapped model equals the base model at initialisation.  The adapter
parameters live in float32 (stable AdamW updates); activations stay in the base dtype.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base
        self.r, self.alpha, self.scale = r, alpha, alpha / r
        self.enabled = True
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if not self.enabled:
            return y
        z = F.linear(F.linear(x.to(torch.float32), self.lora_A), self.lora_B) * self.scale
        return y + z.to(y.dtype)


def apply_lora(model: nn.Module, r: int = 16, alpha: float = 32.0,
               targets=DEFAULT_TARGETS) -> list[str]:
    """Freeze every base parameter, wrap matching nn.Linear modules, return wrapped names."""
    for p in model.parameters():
        p.requires_grad_(False)
    wrapped = []
    for name, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            if isinstance(child, nn.Linear) and cname in targets:
                setattr(mod, cname, LoRALinear(child, r, alpha))
                wrapped.append(f"{name}.{cname}" if name else cname)
    if not wrapped:
        raise ValueError(f"no nn.Linear named {targets} found")
    return wrapped


def lora_parameters(model: nn.Module) -> list[nn.Parameter]:
    return [p for n, p in model.named_parameters() if "lora_" in n]


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if "lora_" in n}


def load_lora_state_dict(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    params = dict(model.named_parameters())
    missing = [k for k in state if k not in params]
    if missing or len([n for n in params if "lora_" in n]) != len(state):
        raise KeyError(f"adapter does not match model (e.g. {missing[:3]})")
    with torch.no_grad():
        for k, v in state.items():
            params[k].copy_(v.to(params[k].device, params[k].dtype))


def set_lora_enabled(model: nn.Module, enabled: bool) -> None:
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.enabled = enabled
