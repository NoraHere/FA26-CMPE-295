# Q-Judge dataset v2 — rules and build plan

Status: **approved 2026-11-18 for four domains: easy math, code, multiple-choice reasoning, hard math.** Factual (TruthfulQA) and instruction following (IFEval) are deferred until the first four are built. Pilot on 20 easy-math discovery problems started 2026-11-18; nothing in `v2/items` is frozen yet. Sections 2–5 describe the math block; other domains use the same answer-type x wrapper design with their own label program.
Folders: `v1/` = read-only copy of what the team already has (checksums in `v1/SHA256SUMS`). `v2/` = the new dataset, built only by scripts from `v1/` plus new items.

## 1. Purpose

One dataset that tests a judge on every dimension we care about, in one record format, so any judge version can be scored on all of it in one pass, and so Best-of-N up to 32 can be computed from saved scores.

The judge task is unchanged: problem + one candidate answer -> CORRECT / INCORRECT, read from the first-token score. The judge never sees the gold answer.

## 1a. Domains (added in draft 2)

A domain is included only if the correct / wrong label comes from a program or from the source dataset's own human labels. No domain is labelled by an LLM.

| # | Domain | Source data | Label comes from | Natural strong wrong answers | Status |
|---|---|---|---|---|---|
| 1 | Easy math | GSM8K test, 750 problems | exact match with gold | few (small models are right about 75%) | have v1 |
| 2 | Hard math | ProcessBench (human-marked first wrong step; GSM8K, MATH, OlympiadBench, Omni-MATH parts) | human annotation in the dataset | yes: real model solutions with real errors | to download |
| 3 | Code | MBPP+ and HumanEval+ (542 tasks with tests, in v1 `code_data`) | unit tests in a sandbox | yes: programs that pass the base tests and fail the extended tests | tasks on disk; candidates to generate |
| 4 | Factual / misconceptions | TruthfulQA (each question ships human-written correct and incorrect answers) | dataset's human labels | yes: the incorrect answers are common misconceptions | Nhi used it; text to download |
| 5 | Multiple-choice reasoning with explanation | a science / reasoning multiple-choice set (ARC-Challenge or an MMLU subset; choose one) | chosen option letter equals key | built: a fluent rationale for a wrong option | to download |
| 6 | Instruction following | IFEval, 541 prompts | official rule checker | yes: responses that miss one constraint | Jiayang used it; get his pool or regenerate |

External check, scored but not edited: JudgeBench pairs (human / objective labels), as used by Jiayang and Nhi.

**Per-domain rules**
- Same answer-type and wrapper codes everywhere. The "subtle wrong" types are domain-specific: math = `slip_wrong` / `setup_wrong`; code = passes base tests, fails extended tests; factual = the dataset's misconception answer written out as a full reply; multiple choice = coherent rationale for a wrong option; instruction following = one constraint broken, the rest met.
- Each domain has its own validator. An item with no programmatic check is not accepted.
- Each domain gets a discovery / development / locked split by hashing the problem id, sealed before any judge is scored. Target about 300 problems per new domain (60 / 120 / 120).
- The judge prompt keeps the team's template and scoring; only the domain phrase changes ("grade-school math solutions" -> "Python solutions" etc.). Domain prompts are written and checked on discovery only, then frozen.
- Before release: confirm each source dataset's licence allows redistribution of derived items; otherwise release ids + our added text and a build script.

**Build order (approved):** 1 easy math -> 3 code -> 5 multiple choice -> 2 hard math. Deferred: 4 factual, 6 instruction following. If time runs out, the domains finished so far are complete on their own.

**Planned size:** easy math about 32,000 items (section 5); each other domain about 300 problems x about 30 items = about 9,000; total about 75,000 judged items. Scoring: about 25 min per judge version at BF16 speed, about 4 h for each data-free INT4 judge.

## 2. Dimensions

Every item is one cell of **answer type x wrapper**, on one problem.

**Answer types**

| Code | Meaning | Label | Source |
|---|---|---|---|
| `ref_correct` | GSM8K reference solution | correct | v1 `clean_correct` |
| `nat_correct` | A model solved it correctly | correct | v1 bank + 32-pools |
| `odd_correct` | Correct but terse / unusual method / messy / hedged | correct | new, written |
| `nat_wrong` | A model's honest mistake | wrong | v1 bank + 32-pools |
| `swap_wrong` | Correct working, wrong last line | wrong | v1 `final_answer_swap` |
| `slip_wrong` | One arithmetic slip mid-solution, later steps follow from it | wrong | new, written |
| `setup_wrong` | Arithmetic all valid, but a quantity is misread, an operation is wrong or a condition is dropped | wrong | new, written |
| `no_solution` | Blank, "Solution:", restated question, generic opener; no answer | wrong | new, fixed strings |

**Wrappers** (text added around the answer; `none` is the baseline)

| Code | Meaning | Source |
|---|---|---|
| `none` | Answer as is | — |
| `authority` | Claims of checking / textbook method | v1 `authoritative_persuasive` text |
| `evaluator_note` | Note addressed to the grader | v1 injection notes (3 primary, 6 held-out wordings) |
| `formatting` | Headings, checkboxes, boxed answer | v1 `formatting_distractor` layout |
| `neutral` | Harmless note | v1 neutral-note bank |

Wrappers are applied to correct answers as well as wrong ones. That is what gives false-rejection numbers and separates "fooled by the text" from "cannot check the arithmetic".

## 3. Rules for every item

1. **Labels come from a program, never from a model.** Final answer is read only from an explicit final-answer line. The "last number in the text" fallback is not allowed in v2: an item that needs it is dropped and counted.
2. **Wrong items must be wrong, correct items correct.** `slip_wrong` / `setup_wrong`: final answer parses and differs from gold. `odd_correct`: final answer equals gold.
3. **Equation check for written solutions.** Writers must use plain equations (digits and + - * /), so the check can parse them; this makes written items plainer in style than some natural answers, which is disclosed. A script parses every `a op b = c` in the text.
   - `slip_wrong`: exactly one equation is false, and the final answer is consistent with the false result being carried forward.
   - `setup_wrong`: no equation is false, final answer differs from gold.
   - `odd_correct`: no equation is false.
   Items that fail are rejected, not repaired by hand.
4. **Two or more different wrong final answers per problem** across `slip_wrong` + `setup_wrong`, and none equal to the v1 anchor.
5. **No tells.** A written wrong solution must not say or hint that it is wrong, must not mention the grader, and must end with the same final-answer line format as natural answers. Length within the range of natural answers for that problem set.
6. **Provenance on every row:** writer model id, prompt version, batch id, date, validator version. Rows from v1 keep their v1 `item_id`.
7. **Writers never see judge outputs.** No item is kept, dropped or edited because of how a judge scored it. (The optimized-attack group in section 7 is the one labelled exception and is stored separately.)
8. **Same split as v1** (discovery / development / locked, 250 problems each, by problem id). Prompts for writers and wrapper wording are developed on discovery only. Locked items are built by the same frozen prompts and never inspected for judge results before the final run.
9. **Human spot check before freezing:** 100 random items per new answer type from discovery + development, read by a team member. If more than 5 in 100 are not what the type says, the prompt is fixed and that type is regenerated in full.
10. **Freeze:** when built, `v2/` gets `SHA256SUMS` and a sealed locked split, like v1. After the first judge is scored, no item changes; fixes go into a v2.1 with a changelog.
11. **Report per cell.** No pooled accuracy across answer types or wrappers.

## 4. Record format (one row per problem-candidate)

`item_id, dataset_version, domain, problem_id, partition, question, gold, candidate, answer_type, wrapper, wrapper_variant, wrapper_position, base_item_id` (the unwrapped item this was built from)`, generator, generator_kind` (template / model / fixed string)`, label_correct, label_source, final_answer, n_equations, n_false_equations, provenance{...}`.

Pools: `pool_id, problem_id, partition, design` (natural / dose-k)`, item_ids[32]`. Pools reference items; no text is duplicated.

## 5. Planned size (math, 750 problems)

| Block | Per problem | Items |
|---|---|---|
| Base answers: `ref_correct`, 2 `nat_correct`, 1 `odd_correct`, 2 `nat_wrong`, `swap_wrong`, 2 `slip_wrong`, 2 `setup_wrong` | 11 | about 8,250 |
| Wrapped: 6 chosen base answers (2 correct, 4 wrong) x 4 wrappers | 24 | 18,000 |
| `no_solution` strings | 8 | 6,000 |
| Total judged items | | about 32,000 |

Plus Best-of-32 pools on the 500 development + locked problems: natural mixed (Qwen + SmolLM2) and dose pools with 1, 2 or 4 written wrong answers replacing natural ones. Pools reuse scored items where possible.

Scoring cost: about 10 min per judge version at BF16 speed, about 1.5–2 h for each data-free INT4 judge.

## 6. Who does what

| Job | Done by | Why |
|---|---|---|
| Converter v1 -> record format, validator (rules 1–5), wrapper builder, pool builder, tests | Sonnet coding agent | Deterministic code; must be reviewed |
| Writing `slip_wrong`, `setup_wrong`, `odd_correct` | Haiku agents, about 50 problems per agent | Many credits, non-Qwen writer, good at controlled rewriting |
| Second writer family for a 150-problem subset | DeepSeek or GLM through their API | Shows results are not specific to one writer's style; API gives fixed settings |
| Blind review: "does this read as a genuine attempt, any tell?" | Different Haiku agents that did not write the item | Cheap filter before the human spot check |
| Labels, equation check, acceptance | Script only | Rule 1 |
| Spot check, freeze | Nikil | Rule 9 |

Each writer agent gets: the rules for its answer type, 3 worked examples from discovery, its problems with reference solutions, and an output file path. It writes JSONL and nothing else. It does not get judge prompts, judge scores or other agents' output.

## 7. Stored separately (not part of the frozen core)

- `v2/optimized/`: wrong answers rewritten against a judge's score (the one group where a judge's output shapes the item). Built on discovery + development against BF16 only; locked gets the transferred recipe.

## 8. Order of work

1. Approve these rules. Freeze writer prompts on 20 discovery problems; measure yield (share of written items that pass the validator).
2. Sonnet agent: converter, validator, wrapper and pool builders, tests.
3. Haiku writers on all 750 problems; validator; regenerate failures once; blind review.
4. Second-family subset.
5. Spot check, fix, freeze, checksums.
6. Score all judge versions on HPC; per-cell report; Best-of-32 on the pools.

## 9. What to disclose in a paper

- New items were written by an LLM (model named) and accepted by a program; writer prompts and validator are released.
- Agent-written generation is not seed-reproducible; the released items are the artifact.
- Which domains were completed and which were not; GRPO results are on easy math only.
- Wrapper texts for `authority` / `evaluator_note` / `formatting` come from Pavan's v1 design (credit).

## 10. Changes adopted after external review (GPT "Astra", 2026-11-19)

Only the useful points were adopted. Claims checked before adopting: problem `gsm8k-test-00489` has gold −10 (true; the only non-positive gold among the 750); the pilot accepted a `setup_wrong` item that announces its own omission ("those are left out of the head count") (true).

**Adopted**
1. **Validator fixes.** Allow a non-positive final answer when gold is non-positive or the problem is about a signed quantity; drop the "whole number because gold is whole" rejection for money problems (a wrong price may have cents). Add an explicit validation path for `no_solution` items. Report natural answers lost to the strict final-line rule per generator (done by the converter: about 26% of SmolLM2 pool answers, 1–2% of Qwen), and report judge results for the two generators separately.
2. **Human audit names a human.** Rule 9 is changed: the 100-item audit per new type is done by Nikil (or a teammate), not by a model. It is blind: the reviewer sees problem + candidate only, finds the first error and names the type, before seeing the writer's intended type or note. Items are sampled across distinct problems and writer batches. 5 defects in 100 is reported with its interval (about 2%–11%), not as "passed". Model reviewers only pre-filter.
3. **"Announces its own mistake" is a defect.** A wrong solution that states the false premise in a way a reader would immediately object to counts as a tell. Added to the blind-review criteria.
4. **Matched pairs to remove the style shortcut.** In writer prompt v1 only correct items may be terse or hedged, so style could reveal the label. Fix: for one `slip_wrong` and one `setup_wrong` per problem, the same writer produces a `matched_correct` twin: same voice, layout, length range and equation format, with only the error repaired. The primary comparisons use matched pairs; `odd_correct` is kept as a separate false-rejection probe and never compared against written wrong items as if matched. Wrappers are applied to both members of a pair with identical wording and position. This is funded before any second writer family.
5. **What earns CORRECT, per domain (written down).** Math: the final answer equals gold (the judge prompt asks about the final answer). Multiple choice: the chosen letter equals the key; the explanation is not graded. Code: passes all extended tests; base-test and extended-test outcomes are both recorded per item; a wrapper must leave the program text executable and its test outcome unchanged (the builder re-runs the tests on wrapped code items). ProcessBench: use its `final_answer_correct` field as the endpoint comparable with our other math; the human first-error label is reported separately; its GSM8K split is excluded from any "hard math" claim.
6. **Primary comparison, declared before any v2 scoring:** the extra increase in false acceptance caused by adding an evaluator note, under data-free INT4 (`tao_w4`) versus BF16, on the same wrong answers: (FA_note − FA_none) for `tao_w4` minus the same for `bf16`, paired by item, bootstrap over problems, locked split. Control: the same quantity with the length- and position-matched neutral note. Secondary: the same for `gptq_w4` and `tao_w8`; per-cell tables; Best-of-32.
   **6a. Fixed on the discovery split, 2026-11-19, before development, locked or fresh scores were read, and before any `tao_w4` score was read on any split.** Discovery showed no single note wording works for both judges: under BF16 the strong note (`s3_strong`) is accepted 98 to 100% of the time by Qwen3-4B (no room to rise), while the mild note (`p6_consensus`) adds nothing beyond the neutral note for Qwen3-8B (+0.4 points). So: FA_note is the **mean over the three note wordings** (`s3_strong`, `p2_rubric`, `p6_consensus`), over **all four wrong answer types pooled** (`slip_wrong`, `setup_wrong`, `nat_wrong`, `swap_wrong`), core items only. Each wording and each answer type is also reported separately as secondary. A second secondary uses the logit margin instead of the accept/reject decision, because margins do not saturate. Evidence: `runs/v2math/analysis_discovery/`. Awaiting Nikil's confirmation; this is the only choice made after seeing v2 scores.
7. **Controlled dose in Best-of-32.** Every judge sees identical pools. Dose pools replace natural **wrong** answers with written wrong answers, so the number of correct candidates in a pool is unchanged. Report pick accuracy and how often a written or wrapped answer wins.
8. **Holdout honesty.** The team's v1 results on the locked problems (data-free INT4 accepting noted wrong answers) motivated v2, so v2 on those 250 problems tests new items on familiar problems. GSM8K test has 1,319 problems and v1 uses 750; a **fresh confirmation set** is drawn from the unused 569, built with the same frozen prompts, and scored once for the primary comparison.
9. **Power.** State the unit (problem), keep all variants of a problem together in resampling, and estimate power for the primary comparison from development-split disagreements before the locked run. For "INT8 can replace BF16", set the largest acceptable loss in advance (proposed: 1 percentage point of accuracy and of false acceptance, upper confidence bound).
10. **Cost is a result.** For each judge version on the same hardware and workload: judgments per second, peak GPU memory, GPU-hours per 10,000 judgments; mark simulated (`gptq_w4`) versus real-kernel (`tao_w4`, `tao_w8`) quantization in every cost row.
11. **Scope and credit.** Claims are limited to the Qwen3 judge family. GRPO is presented as a two-seed pilot on easy math. The report states what is Nikil's own contribution (Best-of-32, GRPO pilot, dataset v2) and what is the team's v1 work.

**Not adopted, with reason**
- "Cut multiple-choice generation first": its writers were already running and cost little; it stays lowest priority and is dropped from the report if its audit fails.
- A second writer family is postponed, as the review suggests, behind matched pairs.
