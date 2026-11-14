"""Offset-shifted round-to-nearest weight grids (fake quantization), shared by jb_eval and S9.

Every nn.Linear inside the decoder blocks is rounded; embeddings and lm_head stay BF16.
Per group of GROUP consecutive input weights, with L = 2**bits levels:
  s = (max - min) / (L - 2),   levels_g = min - (g / N_GRIDS) s + j s,   j = 0..L-1
One step of slack keeps [min, max] covered for every shift, so all grids of a bit width share the
same scale and worst-case error (s / 2); only the offset differs.

Grid names: "bf16" (no rounding), "g05" (INT4, shift 5/16), "i8g05" (INT8, shift 5/16).

Team shifted grids (q-judge core/grids.py shifted, exp6 lottery shift_NN), names "s05" / "i8s05":
  s = (max - min) / (L - 1),   levels = min + (k + delta) s,   k = 0..L-1,   clamped to the end levels
with delta ~ U(-1/2, 1/2) drawn per group: torch.Generator(cpu).manual_seed(1000 + NN), one
torch.rand(rows * groups) per Linear in decoder order (q-judge grid_deltas), so sNN is the team's
shift_NN grid. Max error s/2.
"""

import re

GROUP = 128
N_GRIDS = 16
_NAME = re.compile(r"^(i8)?([gs])(\d+)$")
TEAM_SEED = 1000


def parse_grid(name):
    """'g05' -> (4, 5, 'g'); 'i8s05' -> (8, 5, 's'); 'bf16' -> None."""
    if name == "bf16":
        return None
    m = _NAME.match(name)
    if not m or not 0 <= int(m.group(3)) < N_GRIDS:
        raise ValueError(f"bad grid name {name!r}; expected bf16, [i8]g00..g{N_GRIDS - 1} or [i8]s00..s{N_GRIDS - 1}")
    return (8 if m.group(1) else 4), int(m.group(3)), m.group(2)


def grid_family(name):
    """'g05' -> 'int4', 'i8g05' -> 'int8', 'bf16' -> 'bf16'."""
    spec = parse_grid(name)
    return "bf16" if spec is None else f"int{spec[0]}"


def target_linears(model):
    import torch
    return [(n, m) for n, m in model.model.layers.named_modules() if isinstance(m, torch.nn.Linear)]


def grid_params(w, g, bits=4):
    """Per-group scale and offset of grid g for a (out, in) weight, each shaped (out, in / GROUP, 1)."""
    levels = 2 ** bits
    out_f, in_f = w.shape
    assert in_f % GROUP == 0, f"in_features {in_f} not divisible by {GROUP}"
    x = w.float().reshape(out_f, in_f // GROUP, GROUP)
    lo = x.amin(-1, keepdim=True)
    hi = x.amax(-1, keepdim=True)
    s = ((hi - lo) / (levels - 2)).clamp_min(1e-8)
    return s, lo - (g / N_GRIDS) * s


def team_deltas(shapes, idx):
    """Per-group offsets of the team's shift_<idx> grid for Linears with these (out, in) shapes, given
    in decoder order (q-judge exp6 grid_deltas): one rand draw per Linear from one seeded generator."""
    import torch
    gen = torch.Generator(device="cpu").manual_seed(TEAM_SEED + idx)
    return [torch.rand(o * i // GROUP, generator=gen) - 0.5 for o, i in shapes]


def team_shift_params(w, delta, bits=4):
    """Per-group scale and offset of a team shifted grid, each shaped (out, in / GROUP, 1)."""
    out_f, in_f = w.shape
    x = w.float().reshape(out_f, in_f // GROUP, GROUP)
    lo = x.amin(-1, keepdim=True)
    s = ((x.amax(-1, keepdim=True) - lo) / (2 ** bits - 1)).clamp_min(1e-8)
    return s, lo + delta.to(w.device).float().view_as(lo) * s


def fake_quant(w, g, bits=4, delta=None):
    """Asymmetric RTN of a (out, in) weight on our grid g, or on a team shifted grid when delta (one
    offset per group) is given; returns (dequantized weight, max |err| / s)."""
    import torch
    levels = 2 ** bits
    out_f, in_f = w.shape
    s, off = grid_params(w, g, bits) if delta is None else team_shift_params(w, delta, bits)
    x = w.float().reshape(out_f, in_f // GROUP, GROUP)
    q = torch.clamp(torch.round((x - off) / s), 0, levels - 1)
    deq = q * s + off
    err = float(((deq - x).abs() / s).max())
    return deq.reshape(out_f, in_f).to(w.dtype), err


def apply_grid(linears, original, name):
    """Write grid `name` into the given linears from their BF16 originals; returns max |err| / s."""
    import torch
    spec = parse_grid(name)
    errs = [0.0]
    deltas = (team_deltas([tuple(original[n].shape) for n, _ in linears], spec[1])
              if spec is not None and spec[2] == "s" else None)
    with torch.no_grad():
        for j, (n, m) in enumerate(linears):
            if spec is None:
                m.weight.copy_(original[n])
            else:
                # round on the layer's device even when the originals are kept on the CPU
                deq, e = fake_quant(original[n].to(m.weight.device), spec[1], spec[0],
                                    None if deltas is None else deltas[j])
                m.weight.copy_(deq)
                errs.append(e)
    return max(errs)
