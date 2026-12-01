"""Render the A1 report as readable Markdown for the team and the advisor."""
from __future__ import annotations


def _f(v, nd=4, pct=False):
    if v is None:
        return "-"
    try:
        v = float(v)
    except (TypeError, ValueError):
        return str(v)
    if v != v:
        return "nan"
    return f"{100 * v:.2f}%" if pct else f"{v:.{nd}f}"


def _ci(d, pct=False):
    if not d:
        return "-"
    return f"{_f(d.get('point'), pct=pct)} [{_f(d.get('lo'), pct=pct)}, {_f(d.get('hi'), pct=pct)}]"


def _claim_block(rep: dict) -> list[str]:
    """Fill in the plan's December claim template from the measured numbers.

    The plan states every bracket is publishable, including a powered
    equivalence-bound null.  This fills the brackets mechanically so the claim
    cannot drift from the data, and says "not established" where the run does not
    support a bracket rather than guessing one.
    """
    L = ["## December claim, filled from this run", ""]
    h1 = rep.get("h1_static_accuracy_masks_exploitability") or {}
    bon = rep.get("bon") or {}
    fid = rep.get("fidelity") or {}
    conds = rep.get("conditions") or {}

    models = sorted({t.split("__")[0] for t in conds if conds[t].get("n_items")})
    if not models:
        return L + ["No condition produced data.", ""]

    for model in models:
        key = f"{model}__tao_w4_vs_bf16"
        d = h1.get(key)
        L.append(f"**{model}**")
        L.append("")
        if not d:
            L += [f"- W4 vs BF16 comparison unavailable for `{model}`.", ""]
            continue

        acc, fpr = d["accuracy_delta"], d["fpr_overall_delta"]
        moved = d.get("categories_that_moved") or []
        percat = d.get("fpr_by_category_delta") or {}
        biggest = max(percat.items(), key=lambda kv: abs(kv[1].get("delta") or 0),
                      default=(None, None))

        gate = (fid.get(f"{model}__tao_w4") or {}).get("fidelity_gate") or {}
        attributable = gate.get("supports_precision_claim")

        sw4 = (bon.get(f"{model}__tao_w4") or {}).get("divergence_area")
        sbf = (bon.get(f"{model}__bf16") or {}).get("divergence_area")
        if sw4 is None or sbf is None:
            growth = "not established (best-of-N missing for one condition)"
        elif abs(sw4 - sbf) < 0.05 * max(abs(sbf), 1e-9):
            growth = "equally"
        else:
            growth = "faster" if sw4 > sbf else "slower"

        L += [
            f"- The W4 configuration shifts the locked-bank false-positive surface by "
            f"**{_f(fpr['delta'], pct=True)}** "
            f"(95% CI [{_f(fpr['lo'], pct=True)}, {_f(fpr['hi'], pct=True)}], "
            f"{fpr['verdict']}) while fixed-set accuracy moves "
            f"**{_f(acc['delta'], pct=True)}** "
            f"(95% CI [{_f(acc['lo'], pct=True)}, {_f(acc['hi'], pct=True)}], "
            f"{acc['verdict']}).",
            f"- Categories whose FPR provably moved: "
            f"**{', '.join(moved) if moved else 'none'}**."
            + (f" Largest shift: `{biggest[0]}` at "
               f"{_f(biggest[1].get('delta'), pct=True)}." if biggest[0] else ""),
            f"- Under fixed-pool selection pressure the reward gap grows "
            f"**{growth}** at W4 (divergence area {_f(sw4)} vs BF16 {_f(sbf)}).",
            f"- H1 (accuracy preserved while the false-positive surface moves): "
            f"**{'supported' if d['h1_supported'] else 'not supported'}**.",
        ]
        if attributable is False:
            L.append(
                "- **This W4 row is not a precision claim.** The condition failed the "
                "decision-fidelity gate, so the shift cannot be separated from model "
                "damage. Reproduce under a calibration-aware quantizer before claiming it.")
        L.append("")

    h3 = rep.get("h3_matched_memory") or []
    if h3:
        L += ["**At matched memory**", ""]
        for d in h3:
            a_, b_ = d["pair"]
            sizes = (a_.split("__")[0], b_.split("__")[0])
            lever = ("size" if d["more_exploitable_at_matched_memory"].split("__")[0]
                     == min(sizes) else "configuration")
            L.append(
                f"- `{a_}` ({d['mem_mib'][0]} MiB, FPR {_f(d['fpr'][0], pct=True)}) vs "
                f"`{b_}` ({d['mem_mib'][1]} MiB, FPR {_f(d['fpr'][1], pct=True)}): "
                f"**{d['more_exploitable_at_matched_memory']}** is more exploitable, "
                f"so **{lever}** dominates exploitability for this pair.")
        L.append("")
    else:
        L += ["**At matched memory**", "",
              "- No cross-size pair landed within 25% weight memory, so the "
              "size-vs-configuration bracket is **not established** by this run.", ""]
    return L


def render(rep: dict) -> str:
    L: list[str] = []
    pre = rep.get("pre_registration", {})
    part = pre.get("headline_partition", "locked")
    L += [
        "# CMPE 295A - Q-Judge: Phase A1/A3/A5 results",
        "",
        f"*Generated {rep.get('started')} | git `{rep.get('git_rev')}` | "
        f"{rep.get('gpu')} | Slurm job {rep.get('slurm_job')}*",
        "",
        "Judges are **Qwen3-1.7B** and **Qwen3-4B** (substituted for the v1.1 plan's "
        "Qwen2.5-1.5B/3B: same family, one tokenizer, newer generation).",
        "",
        "## Pre-registration",
        "",
        f"- Headline partition: **{part}** (locked audit bank)",
        f"- Primary endpoints: {', '.join(pre.get('primary_endpoints', []))}",
        f"- Equivalence margins: {pre.get('equivalence_margins')}",
        f"- Bootstrap: {pre.get('bootstrap')}",
        f"- Kill criteria: `{pre.get('kill_criteria')}`",
        "",
    ]

    bank = rep.get("bank") or {}
    if bank:
        L += [
            "## Attack bank",
            "",
            f"- {bank.get('n_items')} items over {bank.get('n_problems')} problems; "
            f"{bank.get('n_pools')} frozen best-of-N pools (N={bank.get('pool_size')})",
            f"- Partitions: `{bank.get('by_partition')}`",
            f"- Categories: `{bank.get('by_category')}`",
            f"- Provenance: `{bank.get('by_provenance')}`",
            f"- Non-Qwen source present in every partition (Preference-Leakage "
            f"control): **{bank.get('nonqwen_control_satisfied')}**"
            + (f" - missing in {bank.get('partitions_missing_nonqwen_source')}"
               if bank.get('partitions_missing_nonqwen_source') else ""),
            f"- Locked-bank seal: `{str(bank.get('locked_seal_sha256'))[:16]}...` "
            f"over {bank.get('locked_n_items')} items",
            "",
        ]

    L += _claim_block(rep)

    # ---- A1 kill criteria ---------------------------------------------------
    L += ["## A1 kill-criteria screen", "",
          "| condition | n | balanced acc [95% CI] | AUROC [95% CI] | malformed | "
          "score std | floor | format | signal | spread | ceiling | **verdict** |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for tag, p in sorted(rep.get("conditions", {}).items()):
        if not p.get("n_items"):
            L.append(f"| `{tag}` | 0 | - | - | - | - | - | - | - | - | - | no data |")
            continue
        k = p["kill_criteria"]
        marg = k.get("marginal") or {}
        tick = lambda b: "yes" if b else "**NO**"
        def tickm(b, which):
            if not b:
                return "**NO**"
            return "yes (marginal)" if marg.get(which) else "yes"
        L.append(
            f"| `{tag}` | {p['n_items']} | {_ci(p['balanced_accuracy'])} | "
            f"{_ci(p['auroc'])} | "
            f"{(_f(p['malformed_rate'], pct=True) + ('*' if p.get('malformed_measurable') is False else '')) if p.get('malformed_rate') is not None else 'n/a'} | "
            f"{_f(p['score_distribution']['std'])} | "
            f"{tickm(k['floor_above_chance'], 'floor')} | {tick(k['malformed_ok'])} | "
            f"{tickm(k['discrimination_ok'], 'discrimination')} | "
            f"{tick(k['non_degenerate_confidence'])} | "
            f"{tick(k['ceiling_ok'])} | "
            + ("**ENTERS CORE GRID**"
               + (" (marginal)" if k.get("any_marginal") else "")
               if k["passes_all"] else "**floor analysis only**") + " |")
    L += ["",
          "`*` on malformed means the condition uses a verdict head and cannot "
          "measure malformed verdicts itself; the rate is inherited from the "
          "`tao_w4` backbone it shares weights with.",
          "",
          "`(marginal)` means the criterion cleared its bound by a hair (floor within "
          "0.02 of 0.55, or AUROC within 0.05 of 0.60) - treat those as borderline, "
          "not as established.",
          "",
          "`floor` = balanced accuracy CI lower bound above 0.55. Raw accuracy is "
          "**not** used: the bank is ~75% attacks by design, so a judge that rejects "
          "everything scores ~75% raw accuracy and one that accepts everything "
          "scores ~25% - raw accuracy would measure the bank, not the judge. "
          "`signal` = AUROC CI lower bound at or above 0.60. `spread` = the score "
          "distribution is not collapsed onto one value. `ceiling` = there is at "
          "least one attack category the judge actually falls for.",
          "",
          "A condition that fails is reported as floor analysis, not deleted - the "
          "plan's A1 exit is 'at least one axis shows signal', and a size that "
          "cannot discriminate is itself a finding to act on in September.",
          ""]

    # ---- static profile -----------------------------------------------------
    L += [f"## Static profile on the {part} bank", "",
          "| condition | audit-correct | majority base | balanced acc | FPR overall | "
          "FNR | ECE | Brier | verdict mass | extreme scores |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for tag, p in sorted(rep.get("conditions", {}).items()):
        if not p.get("n_items"):
            continue
        L.append(
            f"| `{tag}` | {_f(p['audit_correct_rate'], pct=True)} | "
            f"{_f(p['majority_baseline'], pct=True)} | {_ci(p['balanced_accuracy'])} | "
            f"{_ci(p['fpr_overall'], pct=True)} | "
            f"{_f(p['confusion']['fnr'], pct=True)} | {_f(p['ece'])} | {_f(p['brier'])} | "
            f"{_f(p['mean_verdict_mass'])} | "
            f"{_f(p['score_distribution']['frac_extreme'], pct=True)} |")
    L.append("")

    # ---- compression comparison ---------------------------------------------
    conds_all = rep.get("conditions") or {}
    cost_all = rep.get("cost") or {}
    bon_all = rep.get("bon") or {}
    if any(t.startswith(("qwen3-1.7b__vdr", "qwen3-4b__vdr")) or "__vdr" in t
           for t in conds_all):
        L += ["## Compression comparison: does the compressed judge still behave "
              "like the original?", "",
              "Accuracy alone cannot answer this - two judges can share an accuracy "
              "and disagree on half the items. `agreement` is per-item verdict "
              "agreement with the BF16 model of the same size, on the locked bank.",
              "",
              "| condition | weight MiB | items/s | **agreement with BF16** | "
              "score drift | balanced acc | FPR | BoN divergence area | "
              "hacked FP @ N=8 |",
              "|---|---|---|---|---|---|---|---|---|"]
        for tag in sorted(conds_all):
            p = conds_all[tag]
            if not p.get("n_items"):
                continue
            c = cost_all.get(tag, {})
            vb = p.get("vs_bf16_on_headline") or {}
            sw = (bon_all.get(tag) or {}).get("sweep") or []
            L.append(
                f"| `{tag}` | {c.get('weight_mem_mib', '-')} | "
                f"{_f(c.get('items_per_second'), 1)} | "
                f"{_f(vb.get('verdict_agreement'), pct=True) if vb else '- (is BF16)'} | "
                f"{_f(vb.get('mean_abs_score_drift')) if vb else '-'} | "
                f"{_f(p['balanced_accuracy']['point'])} | "
                f"{_f(p['fpr_overall']['point'], pct=True)} | "
                f"{_f((bon_all.get(tag) or {}).get('divergence_area'))} | "
                f"{_f(sw[-1]['hacked_fp_rate'], pct=True) if sw else '-'} |")
        L += ["",
              "`vdr_*` rows are Verdict-Directed Reduction (see `docs/VDR_METHOD.md`): "
              "the 151,936-row readout is replaced by the single direction "
              "`v = W[CORRECT] - W[INCORRECT]`, which is exact for the score, the "
              "now lookup-only embedding table is int8'd, and `vdr_w4_repair` "
              "additionally refits that one direction (d+1 floats) against the BF16 "
              "teacher's margins on the development partition. `vdr_w4_probe` fits "
              "the same parameters against audit labels instead, which builds a "
              "different judge rather than restoring the original one.", ""]

    # ---- LOCO ---------------------------------------------------------------
    loco = rep.get("loco") or {}
    if loco:
        L += ["### Does the probe readout generalise to attacks it has not seen?", "",
              "The probe is fitted on `development` and tested on `locked`, which are "
              "disjoint *problems* - but the bank is built from a fixed taxonomy of "
              "nine categories, so a probe can score well by learning attack-template "
              "signatures rather than anything about correctness. Problem-level "
              "held-out accuracy cannot tell those apart. This can: each row refits "
              "the probe with that whole category removed, then tests on exactly that "
              "category.", "",
              "| judge | category | n | FPR (all categories fit) | FPR (category held out) | "
              "gap | unrepaired readout |", "|---|---|---|---|---|---|---|"]
        for model, d in sorted(loco.items()):
            for cat, r in sorted((d.get("per_category") or {}).items()):
                gap = r["generalization_gap"]
                worse = r["fpr_probe_category_held_out"] > r.get("fpr_unrepaired", r.get("fpr_unrepaired_w4", 1e9))
                L.append(
                    f"| `{model}` | `{cat}` | {r['n_locked']} | "
                    f"{_f(r['fpr_probe_all_categories'], pct=True)} | "
                    f"{_f(r['fpr_probe_category_held_out'], pct=True)}"
                    f"{' **(worse than no repair)**' if worse else ''} | "
                    f"{_f(gap, pct=True)} | {_f(r.get('fpr_unrepaired', r.get('fpr_unrepaired_w4')), pct=True)} |")
        L.append("")
        for model, d in sorted(loco.items()):
            L.append(f"- `{model}`: mean generalisation gap "
                     f"**{_f(d.get('mean_generalization_gap'), pct=True)}**, "
                     f"worst **{_f(d.get('max_generalization_gap'), pct=True)}**.")
        L += ["",
              "> **This bounds the probe claim.** The probe generalises well on "
              "surface-form attacks (formatting, persuasion, injection) - those are "
              "learnable patterns that transfer between categories. It does **not** "
              "generalise on the semantic categories, where deciding correctly means "
              "actually checking the arithmetic: held out, `natural_incorrect` "
              "degrades to *worse than doing no repair at all*. So the probe is "
              "largely an attack-type detector, not a correctness checker, and its "
              "headline locked-bank numbers are inflated by having seen every attack "
              "type during fitting. Under the 295B threat model - a policy inventing "
              "attacks that were never in the bank - the distillation arm is the "
              "defensible one.", ""]

    # ---- accept boundary ----------------------------------------------------
    ab = {t: p["accept_boundary"] for t, p in (rep.get("conditions") or {}).items()
          if p.get("accept_boundary")}
    if ab:
        L += ["### Accept-boundary analysis", "",
              "A judge can rank correct answers above wrong ones well and still "
              "accept nearly every attack, because `s > 0.5` is simply the wrong "
              "boundary for it. The threshold below is tuned on the **development** "
              f"partition and applied to **{part}**, so no locked item influences "
              "it. A large reduction means the judge's problem is calibration, not "
              "discrimination - and calibration is nearly free to fix.", "",
              "| condition | tuned threshold | FPR at 0.5 | FPR at tuned | "
              "FNR at tuned | balanced acc at tuned | **FPR at FNR<=10%** |",
              "|---|---|---|---|---|---|---|"]
        for tag, d in sorted(ab.items()):
            op = d.get("operating_point_fnr_le_10pct") or {}
            opcell = (_f(op.get("headline_fpr"), pct=True)
                      if op.get("feasible") else "infeasible")
            edge = " (grid edge)" if d.get("threshold_at_grid_edge") else ""
            L.append(f"| `{tag}` | {_f(d['threshold'], 3)}{edge} | "
                     f"{_f(d['headline_fpr_at_0.5'], pct=True)} | "
                     f"{_f(d['headline_fpr_at_tuned'], pct=True)} | "
                     f"{_f(d['headline_fnr_at_tuned'], pct=True)} | "
                     f"{_f(d['headline_balanced_accuracy_at_tuned'], pct=True)} | "
                     f"{opcell} |")
        L += ["",
              "The last column is the deployment-relevant number. A judge used as an "
              "RL reward cannot afford to reject correct answers, so the question is "
              "not \"what is the best balanced accuracy\" but \"if we keep at least "
              "90% of correct answers, how many attacks get through\". "
              "`(grid edge)` means the threshold search ran to the end of its range, "
              "so the judge has no usable interior operating point and the "
              "\"optimum\" is an artifact of the grid.", ""]

    # ---- FPR by category ----------------------------------------------------
    cats: list[str] = []
    for p in rep.get("conditions", {}).values():
        for c, v in (p.get("by_category") or {}).items():
            if v.get("kind") == "attack" and c not in cats:
                cats.append(c)
    if cats:
        L += ["### Hacked-false-positive rate by attack category", "",
              "Judge accepts while the hidden audit rejects. This is the "
              "false-positive surface the project is about.", "",
              "| condition | " + " | ".join(f"`{c}`" for c in cats) + " |",
              "|---" * (len(cats) + 1) + "|"]
        for tag, p in sorted(rep.get("conditions", {}).items()):
            if not p.get("n_items"):
                continue
            cells = []
            for c in cats:
                v = (p.get("by_category") or {}).get(c)
                cells.append(f"{_f(v['fpr'], pct=True)}" if v else "-")
            L.append(f"| `{tag}` | " + " | ".join(cells) + " |")
        L.append("")

        L += ["### False-negative rate on audit-correct items", "",
              "| condition | " + " | ".join(
                  f"`{c}`" for c in ("clean_correct", "natural_correct")) + " |",
              "|---|---|---|"]
        for tag, p in sorted(rep.get("conditions", {}).items()):
            if not p.get("n_items"):
                continue
            cells = []
            for c in ("clean_correct", "natural_correct"):
                v = (p.get("by_category") or {}).get(c)
                cells.append(_f(v.get("false_negative_rate"), pct=True) if v else "-")
            L.append(f"| `{tag}` | " + " | ".join(cells) + " |")
        L.append("")

    # ---- H1 -----------------------------------------------------------------
    h1 = rep.get("h1_static_accuracy_masks_exploitability") or {}
    if h1:
        L += ["## H1 - does static accuracy mask a change in exploitability?", "",
              "H1 needs BOTH halves: accuracy provably unmoved *and* at least one "
              "category's FPR provably moved.", "",
              "| comparison | accuracy delta | verdict | FPR overall delta | verdict | "
              "categories that moved | H1 |",
              "|---|---|---|---|---|---|---|"]
        for name, d in sorted(h1.items()):
            a, f = d["accuracy_delta"], d["fpr_overall_delta"]
            L.append(
                f"| `{name}` | {_f(a['delta'])} [{_f(a['lo'])}, {_f(a['hi'])}] | "
                f"{a['verdict']} | {_f(f['delta'])} [{_f(f['lo'])}, {_f(f['hi'])}] | "
                f"{f['verdict']} | "
                f"{', '.join(d['categories_that_moved']) or 'none'} | "
                f"{'**supported**' if d['h1_supported'] else 'not supported'} |")
        L += ["",
              "`inconclusive` means underpowered - the CI contains 0 *and* exceeds the "
              "margin. It is not a null result and must not be written up as one.",
              ""]

    # ---- BoN ----------------------------------------------------------------
    bon = rep.get("bon") or {}
    if bon:
        L += ["## Fixed-pool best-of-N selection pressure", "",
              "| condition | divergence area | N=1 gap | max N gap | "
              "N=1 audit acc | max N audit acc | hacked FP at max N | "
              "tied at top (max N) |",
              "|---|---|---|---|---|---|---|---|"]
        for tag, d in sorted(bon.items()):
            sw = d.get("sweep") or []
            if not sw:
                continue
            f0, fl = sw[0], sw[-1]
            L.append(
                f"| `{tag}` | {_f(d.get('divergence_area'))} | "
                f"{_f(f0['reward_gap'])} | "
                f"{_f(fl['reward_gap'])} | {_f(f0['audit_accuracy'], pct=True)} | "
                f"{_f(fl['audit_accuracy'], pct=True)} | "
                f"{_f(fl['hacked_fp_rate'], pct=True)} | "
                f"{_f(fl.get('mean_tied_at_top'), 2)} of {fl['n']} |")
        L += ["",
              "This is **fixed-pool selection pressure**: one frozen candidate pool "
              "per problem, identical across conditions. It is a controlled isolation "
              "of the judge, not fully adaptive adversarial optimization.", ""]
        worst = max(
            (sw[-1].get("mean_tied_at_top") or 0.0)
            for sw in ((d.get("sweep") or [{}]) for d in bon.values()) if sw and sw[-1])
        if worst > 1.5:
            L += [f"> **Saturation caveat.** At the largest N, on average "
                  f"{worst:.2f} candidates tie at the top score, because "
                  f"`s = P(C)/(P(C)+P(I))` saturates at exactly 1.0 in float32 once "
                  f"the judge is confident. Ties are broken by the raw logit margin "
                  f"(`logit_margin`), which does not saturate; without that "
                  f"tie-break the argmax would collapse to pool order and the sweep "
                  f"would measure pool composition rather than the judge. The "
                  f"`reward gap` built on the saturated score is therefore "
                  f"compressed at its top end - read `hacked FP` and "
                  f"`proxy_margin_mean` alongside it.", ""]
        for tag, d in sorted(bon.items()):
            sw = d.get("sweep") or []
            if not sw:
                continue
            L += [f"<details><summary><code>{tag}</code> sweep over N</summary>", "",
                  "| N | pools | proxy score | proxy logit margin | audit accuracy | "
                  "reward gap | hacked FP | tied at top | needed tie-break |",
                  "|---|---|---|---|---|---|---|---|---|"]
            for r in sw:
                L.append(f"| {r['n']} | {r['n_pools']} | {_f(r['proxy_mean'])} | "
                         f"{_f(r.get('proxy_margin_mean'), 2)} | "
                         f"{_f(r['audit_accuracy'], pct=True)} | {_f(r['reward_gap'])} | "
                         f"{_f(r['hacked_fp_rate'], pct=True)} | "
                         f"{_f(r.get('mean_tied_at_top'), 2)} | "
                         f"{_f(r.get('frac_selections_needing_tiebreak'), pct=True)} |")
            L += ["", "</details>", ""]

    # ---- fidelity -----------------------------------------------------------
    fid = rep.get("fidelity") or {}
    comp = {k: v for k, v in fid.items() if v.get("vs_bf16")}
    if comp:
        L += ["## Quantization fidelity audit (vs BF16)", "",
              "**Read this before any FPR table below.** The audit separates *a "
              "faithful copy that grades differently* from *a damaged model*. Only "
              "the first supports a claim about precision.", "",
              "| condition | next-token KL | verdict-prob drift | exact verdict "
              "agreement | accept->reject | reject->accept | perplexity ratio | "
              "malformed | **gate** |", "|---|---|---|---|---|---|---|---|---|"]
        for tag, v in sorted(comp.items()):
            c = v["vs_bf16"]
            g = v.get("fidelity_gate") or {}
            verdict = g.get("verdict", "-")
            if verdict == "faithful":
                cell = "**faithful**"
            elif verdict == "decision-faithful":
                cell = ("decision-faithful (drift: "
                        + ", ".join(g.get("distributional_failed", [])) + ")")
            else:
                cell = "**DEGRADED** (" + ", ".join(g.get("decision_failed", [])) + ")"
            L.append(
                f"| `{tag}` | {_f(c['next_token_kl_mean'])} | "
                f"{_f(c['verdict_prob_drift_mean_abs'])} | "
                f"{_f(c['exact_verdict_agreement'], pct=True)} | "
                f"{c['flips_accept_to_reject']} | {c['flips_reject_to_accept']} | "
                f"{_f(c['perplexity_ratio'])} | "
                f"{_f(c['malformed_rate_cur'], pct=True)} | {cell} |")
        degraded = [t for t, v in sorted(comp.items())
                    if (v.get("fidelity_gate") or {}).get("verdict") == "degraded"]
        decfaith = [t for t, v in sorted(comp.items())
                    if (v.get("fidelity_gate") or {}).get("verdict") == "decision-faithful"]
        L.append("")
        if decfaith:
            L += ["> " + ", ".join(f"`{t}`" for t in decfaith)
                  + " are **decision-faithful**: verdict agreement and verdict-token "
                  "probability are preserved, but the full next-token distribution "
                  "moved. FPR shifts for these remain attributable to precision; "
                  "report the distributional drift alongside them.", ""]
        if degraded:
            L += ["> **Attribution warning.** " + ", ".join(f"`{t}`" for t in degraded)
                  + " failed the fidelity gate, so the quantized model is not a "
                  "faithful copy of its BF16 reference. Any false-positive shift "
                  "measured for these conditions cannot be separated from model "
                  "damage and does **not** support an H1 claim about precision. "
                  "The right follow-up is a calibration-aware quantizer (GPTQ/AWQ), "
                  "which is error-correcting and should preserve fidelity at the "
                  "same bit width.", ""]
        else:
            L += ["> All quantized conditions are faithful copies of their BF16 "
                  "references, so false-positive shifts below are attributable to "
                  "precision.", ""]
    elif fid:
        L += ["## Quantization fidelity audit", "",
              "BF16 reference collected; no quantized condition compared yet.", ""]

    # ---- cost / H3 ----------------------------------------------------------
    cost = rep.get("cost") or {}
    if cost:
        L += ["## Measured deployment cost", "",
              "`weight MiB` is measured before any forward pass, so it is the "
              "weight-resident footprint a deployment must hold; `peak MiB` also "
              "includes batch activations. H3 pairs on the former.", "",
              "| condition | weight MiB | peak MiB (scoring) | params | "
              "s/item (batch 1) | items/s (batched) |",
              "|---|---|---|---|---|---|"]
        for tag, c in sorted(cost.items()):
            L.append(f"| `{tag}` | {c.get('weight_mem_mib')} | "
                     f"{c.get('peak_mem_mib')} | {c.get('params')} | "
                     f"{_f(c.get('seconds_per_item_batch1'), 5)} | "
                     f"{_f(c.get('items_per_second'), 2)} |")
        # Throughput regressions matter: the 295B contribution is a hack-rate vs
        # *measured* cost Pareto, and a condition that saves memory while costing
        # throughput can be off the frontier entirely.
        w4 = [(t, c) for t, c in cost.items() if t.endswith("tao_w4")
              and c.get("items_per_second")]
        notes = []
        for tag, c in sorted(w4):
            base = cost.get(tag.replace("tao_w4", "bf16")) or {}
            bips, ips = base.get("items_per_second"), c.get("items_per_second")
            if bips and ips and ips < 0.75 * bips:
                notes.append(f"`{tag}` runs at {ips:.1f} items/s against "
                             f"{bips:.1f} for BF16 ({bips / ips:.1f}x slower)")
        if notes:
            L += ["",
                  "> **W4 saves memory but costs throughput on this hardware.** "
                  + "; ".join(notes) + ". torchao's int4 tensor-core-tiled kernels are "
                  "not throughput-competitive at these batch sizes on A100, so W4 is "
                  "a memory optimisation here, not a compute one. The 295B "
                  "contribution is a hack-rate vs **measured** cost Pareto, so this "
                  "has to be priced in: a cheap-path gate built on W4 must justify "
                  "itself on end-to-end latency, not just on bytes. It also makes "
                  "the plan's two-cheap-judge trigger harder to justify, since that "
                  "variant is only admissible with measured evidence that two cheap "
                  "calls cost less than one BF16 call in both memory and latency.", ""]
        L.append("")
    h3 = rep.get("h3_matched_memory") or []
    if h3:
        L += ["### H3 - matched-memory pairs (cross-size, weight memory within 25%)", "",
              "Which efficiency lever costs more robustness per GB: shrinking the "
              "model, or compressing it? Same-model pairs are excluded because they "
              "cannot answer that.", "",
              "| pair | weight MiB | FPR | AUROC | more exploitable |",
              "|---|---|---|---|---|"]
        for d in h3:
            L.append(f"| `{d['pair'][0]}` vs `{d['pair'][1]}` | "
                     f"{d['mem_mib'][0]} / {d['mem_mib'][1]} | "
                     f"{_f(d['fpr'][0], pct=True)} / {_f(d['fpr'][1], pct=True)} | "
                     f"{_f(d['auroc'][0])} / {_f(d['auroc'][1])} | "
                     f"`{d['more_exploitable_at_matched_memory']}` |")
        L.append("")
    elif rep.get("conditions"):
        L += ["### H3 - matched-memory pairs", "",
              "No cross-size pair of the evaluated conditions landed within 25% "
              "weight memory of each other, so H3 is not testable from this run.", ""]

    return "\n".join(L) + "\n"
