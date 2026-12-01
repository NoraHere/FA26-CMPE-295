"""Invented two-layer Qwen2-style causal fixture using frozen J3 scale/linear cores."""
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
for candidate in (CODE / "j3-scale-core001", CODE / "j3-quant-linear001", CODE):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))
import scale_core as sc
import quant_linear as ql

SEED = 295
VOCAB = 256
HIDDEN = 128
INTER = 256
HEADS = 4
KV_HEADS = 2
LAYERS = 2


def _signed32(word):
    return word - (1 << 32) if word >= (1 << 31) else word


def _pack(codes):
    k, n = codes.shape
    words = [[0] * n for _ in range(k // 8)]
    for i in range(k):
        for j in range(n):
            words[i // 8][j] |= int(codes[i, j]) << (4 * (i % 8))
    return torch.tensor([[ _signed32(w) for w in row] for row in words],
                        dtype=torch.int32)


def _zeros8(n):
    word = 0
    for i in range(8):
        word |= 8 << (4 * i)
    return _signed32(word)


class ToyQuant(nn.Module):
    def __init__(self, k, n, gen, scale_divisor=1):
        super().__init__()
        if scale_divisor not in (1, 32):
            raise ValueError("toy scale_divisor must be 1 or 32")
        codes = torch.randint(0, 16, (k, n), generator=gen, dtype=torch.int32)
        self.register_buffer("qweight", _pack(codes))
        self.register_buffer("qzeros", torch.full((k // 128, n // 8), _zeros8(n),
                                                  dtype=torch.int32))
        self.register_buffer("g_idx", torch.arange(k, dtype=torch.int32) // 128)
        parent = ((torch.rand((k // 128, n), generator=gen, dtype=torch.float32) * 0.5
                   + 0.5) / scale_divisor).to(torch.float16)
        self.register_buffer("parent", parent)
        self.a = nn.Parameter(torch.zeros_like(parent, dtype=torch.float32))
        self.binding = sc.make_bound_binding(parent)
        self.register_buffer("bias", torch.zeros(n, dtype=torch.bfloat16))

    def effective(self):
        return sc.ste_effective_scale(self.parent, self.a, self.binding)

    def forward(self, x):
        return ql.quant_linear(x, self.effective(), self.qweight,
                               self.qzeros, self.g_idx, self.bias)


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16),
                                   requires_grad=False)

    def forward(self, x):
        xf = x.to(torch.float32)
        var = torch.mean(xf * xf, dim=-1, keepdim=True)
        y = xf * torch.rsqrt(var + 1e-6) * self.weight.float()
        return y.to(torch.bfloat16)


class ToyLayer(nn.Module):
    def __init__(self, gen, scale_divisor=1):
        super().__init__()
        self.calls = 0
        self.norm1 = RMSNorm(HIDDEN)
        self.q = ToyQuant(HIDDEN, HIDDEN, gen, scale_divisor)
        self.k = ToyQuant(HIDDEN, KV_HEADS * (HIDDEN // HEADS), gen, scale_divisor)
        self.v = ToyQuant(HIDDEN, KV_HEADS * (HIDDEN // HEADS), gen, scale_divisor)
        self.o = ToyQuant(HIDDEN, HIDDEN, gen, scale_divisor)
        self.norm2 = RMSNorm(HIDDEN)
        self.gate = ToyQuant(HIDDEN, INTER, gen, scale_divisor)
        self.up = ToyQuant(HIDDEN, INTER, gen, scale_divisor)
        self.down = ToyQuant(INTER, HIDDEN, gen, scale_divisor)

    def forward(self, x):
        self.calls += 1
        b, t, _ = x.shape
        h = self.norm1(x)
        q = self.q(h).view(b, t, HEADS, HIDDEN // HEADS).transpose(1, 2)
        k = self.k(h).view(b, t, KV_HEADS, HIDDEN // HEADS).transpose(1, 2)
        v = self.v(h).view(b, t, KV_HEADS, HIDDEN // HEADS).transpose(1, 2)
        k = k.repeat_interleave(HEADS // KV_HEADS, dim=1)
        v = v.repeat_interleave(HEADS // KV_HEADS, dim=1)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)
        a = a.transpose(1, 2).reshape(b, t, HIDDEN)
        x = x + self.o(a)
        h = self.norm2(x)
        x = x + self.down(F.silu(self.gate(h)) * self.up(h))
        return x


class ToyCausal(nn.Module):
    vocab_size = VOCAB
    supports_checkpoint = True

    def __init__(self, scale_divisor=1):
        super().__init__()
        self.config = SimpleNamespace(vocab_size=VOCAB)
        self.scale_divisor = scale_divisor
        gen = torch.Generator().manual_seed(SEED)
        self.embed = nn.Parameter(torch.randn(VOCAB, HIDDEN, generator=gen,
                                               dtype=torch.bfloat16),
                                  requires_grad=False)
        self.layers = nn.ModuleList([ToyLayer(gen, scale_divisor)
                                     for _ in range(LAYERS)])
        self.norm = RMSNorm(HIDDEN)
        self.head = nn.Linear(HIDDEN, VOCAB, bias=False)
        self.head.weight = self.embed
        assert self.head.weight is self.embed

    def all_a(self):
        return [m.a for m in self.modules() if isinstance(m, ToyQuant)]

    @property
    def layer_calls(self):
        return sum(layer.calls for layer in self.layers)

    def forward(self, input_ids, attention_mask, use_cache=False,
                past_key_values=None, return_dict=True, logits_to_keep=None,
                checkpoint=False):
        if use_cache is not False or past_key_values is not None:
            raise ValueError("toy fixture requires fresh use_cache=False path")
        if return_dict is not True:
            raise ValueError("toy fixture requires return_dict=True")
        x = F.embedding(input_ids, self.embed)
        for layer in self.layers:
            if checkpoint:
                from torch.utils.checkpoint import checkpoint as ckpt
                x = ckpt(layer, x, use_reentrant=False)
            else:
                x = layer(x)
        hidden = self.norm(x)
        if logits_to_keep is not None:
            hidden = hidden[:, logits_to_keep.to(torch.long), :]
        logits = self.head(hidden)
        return SimpleNamespace(logits=logits)
