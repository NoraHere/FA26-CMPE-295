"""Native guard gate for the frozen layer-25 patch: a CAPTURE-LEVEL local-perturbation check.

Reads the frozen plan, the baseline/candidate diagnostic captures and the patch record, and checks on the selected
teacher-forced rows only:
  * layer25 down_input is EXACTLY equal between captures (shape, dtype, values);
  * layer25 down_output is finite and shaped [nrows, 2048] in both captures;
  * every UNEDITED output column is EXACTLY unchanged (no tolerance);
  * for each hard guard example, over its numeric plan rows (never marker rows) and all 2048 outputs,
    ||Ycand - Ybase|| / ||Ybase|| (float64) <= 0.005 (a zero baseline norm passes only with a zero difference).
This is NOT an accuracy result and says nothing about agent advantage. It creates/evaluates no weights.
Exit code 0 only if every check passes; the JSON report goes to a NEW path.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import sha256_file, to_jsonable, write_new_json  # noqa: E402

LAYER = 25
MODULE = f"model.layers.{LAYER}.mlp.down_proj"
N_OUT = 2048
GUARD_NUMBERS = [3307, 1945, 926, 3628, 1657, 4315]
GUARD_IDS = [f"gsm8k-main-train-{n}" for n in GUARD_NUMBERS]
THRESHOLD = 0.005
KEY_IN, KEY_OUT = f"layer{LAYER:02d}.down_input", f"layer{LAYER:02d}.down_output"


def evaluate_gate(plan: dict, x_base, x_cand, y_base, y_cand, edited_cols) -> dict:
    """Pure gate logic on in-memory tensors. Returns a report with `failures` (empty list <=> pass)."""
    nrows = len(plan["rows"])
    failures = []
    rep = {"nrows": nrows, "threshold": THRESHOLD, "layer": LAYER}
    rep["input_equal_exact"] = bool(x_base.shape == x_cand.shape and x_base.dtype == x_cand.dtype
                                    and torch.equal(x_base, x_cand))
    rep["input_shapes"] = [list(x_base.shape), list(x_cand.shape)]
    if x_base.dim() != 2 or x_base.shape[0] != nrows:
        failures.append(f"down_input shape {list(x_base.shape)} is not [nrows={nrows}, K]")
    if not rep["input_equal_exact"]:
        failures.append("layer25 down_input differs between baseline and candidate captures")
    rep["output_shapes"] = [list(y_base.shape), list(y_cand.shape)]
    shape_ok = tuple(y_base.shape) == tuple(y_cand.shape) == (nrows, N_OUT)
    if not shape_ok:
        failures.append(f"down_output shapes {rep['output_shapes']} != [{nrows}, {N_OUT}] in both captures")
    finite = {"baseline": bool(torch.isfinite(y_base.double()).all()), "candidate": bool(torch.isfinite(y_cand.double()).all())}
    rep["outputs_finite"] = finite
    if not all(finite.values()):
        failures.append(f"non-finite down_output values: {finite}")
    cols = sorted({int(c) for c in edited_cols})
    rep["edited_columns"] = cols
    if not cols or cols[0] < 0 or cols[-1] >= N_OUT:
        failures.append("edited output columns missing or outside [0, 2048)")
    rep["unedited_columns_exactly_unchanged"] = None
    rep["guards"] = {}
    if failures:   # the numeric checks are meaningless without these preconditions; report and stop
        rep["failures"], rep["passed"] = failures, False
        return rep
    yb, yc = y_base.double(), y_cand.double()
    keep = torch.ones(N_OUT, dtype=torch.bool)
    keep[cols] = False
    changed = int((yc[:, keep] != yb[:, keep]).sum())
    rep["unedited_columns_changed_elements"] = changed
    rep["unedited_columns_exactly_unchanged"] = changed == 0
    rep["edited_columns_changed_elements"] = int((yc[:, ~keep] != yb[:, ~keep]).sum())
    if changed:
        failures.append(f"{changed} elements changed in unedited output columns (exact equality required)")
    present = {e["id"] for e in plan["examples"]}
    for gid in GUARD_IDS:
        idx = [r["row"] for r in plan["rows"] if r["example_id"] == gid and r["kind"] == "numeric"]
        g = {"numeric_rows": len(idx), "in_plan": gid in present}
        if not idx:
            failures.append(f"{gid}: no numeric plan rows")
            rep["guards"][gid] = {**g, "passed": False}
            continue
        base, diff = yb[idx], yc[idx] - yb[idx]
        bn, dn = float(torch.linalg.norm(base.reshape(-1))), float(torch.linalg.norm(diff.reshape(-1)))
        if bn == 0.0:   # no epsilon: a zero baseline passes only if nothing changed
            rel, ok = (0.0, True) if dn == 0.0 else (None, False)
        else:
            rel = dn / bn
            ok = rel <= THRESHOLD
        rep["guards"][gid] = {**g, "baseline_norm": bn, "diff_norm": dn, "relative_perturbation": rel,
                              "outputs_per_row": N_OUT, "passed": ok}
        if not ok:
            failures.append(f"{gid}: relative perturbation {rel} > {THRESHOLD}" if rel is not None
                            else f"{gid}: zero baseline norm with nonzero difference")
    rep["failures"], rep["passed"] = failures, not failures
    return rep


def _load(cap_dir, plan_sha):
    from safetensors import safe_open
    d = Path(cap_dir)
    summary = json.loads((d / "capture_summary.json").read_text())
    cap_sha = sha256_file(d / "capture.safetensors")
    problems = []
    if summary.get("plan_sha256") != plan_sha:
        problems.append(f"{cap_dir}: summary plan_sha256 != frozen plan hash")
    if summary.get("capture_sha256") != cap_sha:
        problems.append(f"{cap_dir}: capture.safetensors hash != summary capture_sha256")
    with safe_open(str(d / "capture.safetensors"), framework="pt", device="cpu") as f:
        tensors = (f.get_tensor(KEY_IN), f.get_tensor(KEY_OUT))
    return tensors, {"capture_dir": str(d), "capture_sha256": cap_sha, "summary_plan_sha256": summary.get("plan_sha256"),
                     "summary_capture_sha256": summary.get("capture_sha256"), "summary_label": summary.get("label")}, problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plan", required=True)
    ap.add_argument("--base-capture", required=True)
    ap.add_argument("--cand-capture", required=True)
    ap.add_argument("--patch-record", required=True)
    ap.add_argument("--out", required=True, help="NEW JSON report path")
    a = ap.parse_args(argv)
    plan = json.loads(Path(a.plan).read_text())
    plan_sha = sha256_file(a.plan)
    (xb, yb), base_info, p1 = _load(a.base_capture, plan_sha)
    (xc, yc), cand_info, p2 = _load(a.cand_capture, plan_sha)
    rec = json.loads(Path(a.patch_record).read_text())
    problems = p1 + p2
    if rec.get("module") != MODULE:
        problems.append(f"patch record module {rec.get('module')!r} != {MODULE}")
    edited = [e["output"] for e in rec.get("actual_edits", [])]
    rep = evaluate_gate(plan, xb, xc, yb, yc, edited)
    rep["failures"] = problems + rep["failures"]
    rep["passed"] = not rep["failures"]
    rep.update(plan_sha256=plan_sha, patch_record_sha256=sha256_file(a.patch_record), baseline=base_info,
               candidate=cand_info, patch_module=rec.get("module"), patch_run_id=rec.get("run_id"),
               guard_ids=GUARD_IDS,
               scope="capture-level local perturbation check on selected teacher-forced rows; NOT accuracy and not an "
                     "agent-advantage result; creates and evaluates no weights")
    write_new_json(a.out, rep)
    print(json.dumps(to_jsonable({k: rep[k] for k in ("passed", "failures", "input_equal_exact",
                                                      "unedited_columns_exactly_unchanged")}
                                 | {"guards": {g: v.get("relative_perturbation") for g, v in rep["guards"].items()}}), indent=1))
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
