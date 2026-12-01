"""GPTAQ branch of qjudge.core.simquant.gptq: reduces to GPTQ when the two input streams agree,
and lowers the asymmetric objective ||X_fp W^T - X Q^T||^2 when they differ."""
import tests._testenv  # noqa: F401
import torch

from qjudge.core.simquant import gptq


def _data(seed=0, n=3000, cols=256, rows=48, drift=0.3):
    g = torch.Generator().manual_seed(seed)
    mix = torch.randn(cols, cols, generator=g) / cols ** 0.5 + torch.eye(cols)
    xf = torch.randn(n, cols, generator=g) @ mix                 # full-precision inputs
    x = xf + drift * torch.randn(n, cols, generator=g) @ mix      # inputs after upstream quantization
    W = torch.randn(rows, cols, generator=g) * 0.05
    H = (2 / n) * x.t() @ x
    D = (2 / n) * (xf - x).t() @ x
    return xf, x, W, H, D


def obj(xf, x, W, Q):
    return float(((xf @ W.t() - x @ Q.t()) ** 2).sum())


def test_zero_residual_is_gptq():
    xf, x, W, H, D = _data()
    q0, l0 = gptq(W, H, 4)
    q1, l1 = gptq(W, H, 4, dXXT=torch.zeros_like(H))
    assert torch.equal(q0, q1) and l0 == l1


def test_asymmetric_objective_improves():
    for seed in range(3):
        xf, x, W, H, D = _data(seed)
        q0, _ = gptq(W, H, 4)
        qa, _ = gptq(W, H, 4, dXXT=D, alpha=0.25)
        qb, _ = gptq(W, H, 4, dXXT=D, alpha=1.0)
        o0, oa, ob = obj(xf, x, W, q0), obj(xf, x, W, qa), obj(xf, x, W, qb)
        print(f"seed {seed}: gptq {o0:.2f}  gptaq a=0.25 {oa:.2f}  a=1 {ob:.2f}")
        assert oa < o0 and ob < oa
        # still on the 4-bit grid: at most 16 distinct values per row per group of 128 columns
        assert max(len(torch.unique(qa[r, c:c + 128])) for r in range(qa.shape[0]) for c in (0, 128)) <= 16


if __name__ == "__main__":
    test_zero_residual_is_gptq(); test_asymmetric_objective_improves(); print("ok")
