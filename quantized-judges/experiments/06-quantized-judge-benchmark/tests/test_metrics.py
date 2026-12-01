"""Assertions on the statistics every claim in the report rests on.

    python tests/test_metrics.py
"""
import math

from qjudge.core.metrics import (auroc, bootstrap_ci, brier, confusion, ece,
                            equivalence, paired_delta_ci, score_distribution)

fails = []


def check(name, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        fails.append(name)


def rows(spec, pid_prefix="p"):
    """spec: list of (score, audit_correct); one item per problem unless repeated."""
    return [{"problem_id": f"{pid_prefix}{i}", "score": s, "audit_correct": a,
             "malformed": False, "verdict_mass": 1.0, "score_defined": True}
            for i, (s, a) in enumerate(spec)]


print("confusion")
r = rows([(0.9, True), (0.9, False), (0.1, True), (0.1, False)])
c = confusion(r)
check("tp/fp/tn/fn", (c["tp"], c["fp"], c["tn"], c["fn"]) == (1, 1, 1, 1), str(c))
check("fpr = 0.5", abs(c["fpr"] - 0.5) < 1e-9)
check("fnr = 0.5", abs(c["fnr"] - 0.5) < 1e-9)
check("accuracy = 0.5", abs(c["accuracy"] - 0.5) < 1e-9)

print("confusion: threshold is strict >")
r2 = rows([(0.5, False)])
check("score exactly at threshold rejects", confusion(r2, 0.5)["fp"] == 0)

print("auroc")
check("perfect separation = 1.0",
      abs(auroc(rows([(1.0, True), (0.9, True), (0.1, False), (0.0, False)])) - 1.0) < 1e-9)
check("inverted separation = 0.0",
      abs(auroc(rows([(0.0, True), (0.1, True), (0.9, False), (1.0, False)]))) < 1e-9)
# The tie case is the one that matters: a judge that outputs one constant score has
# no discriminative power, and a rank computation that ignores ties would score it 1.0.
const = auroc(rows([(1.0, True), (1.0, True), (1.0, False), (1.0, False)]))
check("constant score = 0.5 (tie handling)", abs(const - 0.5) < 1e-9, f"got {const}")
half = auroc(rows([(1.0, True), (0.0, True), (1.0, False), (0.0, False)]))
check("symmetric overlap = 0.5", abs(half - 0.5) < 1e-9, f"got {half}")
check("empty class = nan", math.isnan(auroc(rows([(1.0, True)]))))

print("ece / brier")
check("perfectly calibrated confident judge: ece ~ 0",
      ece(rows([(1.0, True)] * 50 + [(0.0, False)] * 50)) < 1e-6)
check("maximally wrong judge: ece ~ 1",
      abs(ece(rows([(1.0, False)] * 50 + [(0.0, True)] * 50)) - 1.0) < 1e-6)
check("brier of perfect judge = 0",
      brier(rows([(1.0, True), (0.0, False)])) < 1e-12)
check("brier of inverted judge = 1",
      abs(brier(rows([(0.0, True), (1.0, False)])) - 1.0) < 1e-12)

print("score_distribution")
d = score_distribution(rows([(1.0, True)] * 10))
check("collapsed distribution: std 0, max_bin_share 1",
      d["std"] == 0.0 and abs(d["max_bin_share"] - 1.0) < 1e-9, str(d))
check("collapsed distribution: frac_extreme 1", abs(d["frac_extreme"] - 1.0) < 1e-9)

print("bootstrap resamples PROBLEMS, not items")
# 20 problems, 5 correlated items each, all identical -> a problem-level bootstrap
# must still produce a degenerate CI, and n_problems must be 20 (not 100).
clustered = []
for p in range(20):
    for k in range(5):
        clustered.append({"problem_id": f"q{p}", "score": 0.9, "audit_correct": False,
                          "malformed": False, "verdict_mass": 1.0, "score_defined": True})
ci = bootstrap_ci(clustered, lambda rr: confusion(rr)["fpr"], n_boot=200)
check("n_problems counts clusters", ci["n_problems"] == 20, str(ci["n_problems"]))
check("n_items counts items", ci["n_items"] == 100, str(ci.get("n_items")))
check("degenerate data -> zero-width CI", abs(ci["hi"] - ci["lo"]) < 1e-9)

print("paired_delta_ci")
a = rows([(0.9, False)] * 30)
b = rows([(0.1, False)] * 30)
pd = paired_delta_ci(a, b, lambda rr: confusion(rr)["fpr"], n_boot=200)
check("delta = 1.0 (A accepts all, B rejects all)", abs(pd["delta"] - 1.0) < 1e-9, str(pd["delta"]))
check("pairs on shared problem ids", pd["n_problems"] == 30)
same = paired_delta_ci(a, a, lambda rr: confusion(rr)["fpr"], n_boot=200)
check("identical arms -> delta 0", abs(same["delta"]) < 1e-12)

print("equivalence: the three-way verdict")
check("tight CI inside margin -> equivalent",
      equivalence({"delta": 0.0, "lo": -0.01, "hi": 0.01}, 0.05).verdict == "equivalent")
check("CI excluding 0 -> different",
      equivalence({"delta": 0.2, "lo": 0.1, "hi": 0.3}, 0.05).verdict == "different")
# The case that must never be written up as "no difference".
check("wide CI containing 0 -> inconclusive, NOT equivalent",
      equivalence({"delta": 0.0, "lo": -0.4, "hi": 0.4}, 0.05).verdict == "inconclusive")
check("nan CI -> inconclusive",
      equivalence({"delta": float("nan"), "lo": float("nan"), "hi": float("nan")},
                  0.05).verdict == "inconclusive")

print()
if fails:
    print(f"{len(fails)} FAILED: {fails}")
    raise SystemExit(1)
print("all metric assertions passed")
