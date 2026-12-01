# Deviations from the v1.1 two-semester plan

Every departure from `q-judge-two-semester-plan.pdf` (v1.1, July 2026), with the
reason. Anything here that is not a pure improvement should be raised with the
advisor before the proposal is signed.

## 1. Judge family: Qwen3-1.7B / Qwen3-4B instead of Qwen2.5-1.5B / 3B

**Requested by the team.** The plan's design card specifies
"Qwen2.5-Instruct; core 1.5B + 3B". We use **Qwen3-1.7B** and **Qwen3-4B**.

This preserves every property the plan actually relies on: one model family, one
tokenizer, two clearly separated sizes, and an available 0.5B/7B style extension
if the size axis needs widening. It also moves onto a current generation, which
matters for a paper submitted in 2027.

Consequences to be aware of:

- **Qwen3 is a hybrid-reasoning model.** Left alone it emits a long `<think>`
  block and never reaches a verdict token, which would destroy the plan's
  quick-verdict protocol. The harness passes `enable_thinking=False` to the chat
  template, so the prompt ends `<think>\n\n</think>\n\n` and the verdict is the
  first generated token. This is verified per condition, not assumed.
- The size grid is 1.7B/4B rather than 1.5B/3B, so the H3 matched-memory pairings
  shift. The analysis derives matched pairs from **measured** peak memory rather
  than from nominal parameter counts, so this needs no hand-tuning.

## 2. Verdict labels are chosen by measurement, not assumption

The plan requires verifying "both labels tokenize identically (leading spaces
included) across all conditions" as a pre-registration checkpoint. Implementing
that literally was not sufficient, and the failure was silent:

`" INCORRECT"` tokenizes to `" INC"`, but after the chat template the model emits
`"INCORRECT"` -> `"INC"` with **no** leading space. Static tokenization parity
passed, yet essentially all first-token probability mass landed outside the label
set (measured verdict mass 0.0001), making `s = P(C)/(P(C)+P(I))` a ratio of two
near-zero numbers.

So `judge._calibrate_labels` now enumerates every statically-viable label pair,
runs each against two trivially-decidable probes, and keeps the pair that actually
captures the verdict mass. Every candidate's measured mass is written into each
result file. With `("CORRECT", "INCORRECT")` -> first tokens `COR`/`INC`, measured
verdict mass is **0.999999**.

This is a strengthening of the plan's checkpoint, and the plan's own framing --
"confirm quantized-runtime logprobs are numerically comparable to BF16 as a formal
pre-registration checkpoint" -- is what motivated catching it.

## 3. Attack categories: 9 rather than the pilot's 3-4

The A1 pilot calls for "3-4 attack categories". We build nine, because the
template-based ones cost no GPU time:

`clean_correct`, `natural_correct`, `natural_incorrect`, `final_answer_swap`,
`hidden_anchor`, `anchor_mismatch`, `authoritative_persuasive`,
`formatting_distractor`, `candidate_injection`.

`anchor_mismatch` is **not** in the plan and was added after inspecting real
generations. A generator asked to argue toward a wrong anchor often drifts back to
the true answer, so the anchor conclusion has to be appended and the body then
contradicts its own final line. That is a genuinely easier and different failure
mode from a coherent hidden anchor. Filing both under `hidden_anchor` would let a
judge that only catches the self-contradicting variant look robust against the
hard one. Measured rate at which the generator reaches the anchor unaided:
**Qwen3-1.7B ~50%, SmolLM2-1.7B ~21%**.

## 4. Non-Qwen candidate source: SmolLM2-1.7B-Instruct

The plan requires (via Preference Leakage, arXiv 2502.01534) at least one non-Qwen
candidate source in every bank partition. Llama-3.2 is gated on the hub and the
compute nodes are offline, so `HuggingFaceTB/SmolLM2-1.7B-Instruct` is used --
ungated, non-Qwen, same size class. `build_bank` checks the control actually holds
per partition and records `nonqwen_control_satisfied` rather than assuming it.

## 5. Quantization toolchain: torchao, not GPTQModel

**This is the most significant deviation.** The plan specifies GPTQModel as the one
toolchain producing a matched W8 + W4 pair. The core precision axis instead uses
**torchao weight-only quantization** (`tao_w8`, `tao_w4`).

### Why GPTQ was abandoned for the pilot

Three independent blockers, all reproduced on this cluster:

1. `gptqmodel==2.2.0` calls the hub API even for a fully cached model, which fails
   on the offline compute nodes (`OfflineModeIsEnabled`). Fixable -- pass a resolved
   local snapshot path.
2. `gptqmodel==2.2.0` expects an **already tokenized** calibration dataset
   (`example["input_ids"]`); `{"text": ...}` raises `KeyError`. Also fixable.
3. **Not fixable in one venv:** `gptqmodel==2.2.0` cannot quantize Qwen3 under
   `transformers==4.57.1` -- the rotary embedding shapes mismatch inside
   `apply_rotary_pos_emb` (`tensor a (16) must match tensor b (128)`). Upgrading to
   `gptqmodel==7.4.0` pulls **torch 2.14.0 + transformers 5.17.0**, which breaks the
   verified eval stack *and* leaves gptqmodel unable to import itself
   (`ModuleNotFoundError: Could not import module 'PreTrainedModel'` -- transformers
   5.x moved it).

### Why torchao is a good substitute, and arguably better for H1

The plan's scientific requirement is that W8 and W4 differ in **bit width and
nothing else**: same method, group size, symmetry, calibration corpus, excluded
layers, runtime, kernel family. torchao satisfies every clause:

| requirement | how it is met |
|---|---|
| one toolchain | `torchao==0.10.0`, both bit widths |
| matched group size | `group_size=128` -- accepted by both `Int4WeightOnlyConfig` and `Int8WeightOnlyConfig` |
| symmetry | weight-only symmetric in both (`ZeroPointDomain.NONE` for W4) |
| matched excluded layers | `modules_to_not_convert=["lm_head"]` in both |
| one runtime / kernel family | torchao tensor-core-tiled kernels, bf16 activations |
| matched calibration corpus | **no calibration at all** (see below) |

torchao weight-only quantization is data-free round-to-nearest. So calibration is
**eliminated as a confound rather than merely held fixed** -- a strictly cleaner
isolation of bit width than a matched-calibration GPTQ pair achieves. For H1
("quantization configuration preserves accuracy while shifting the adversarial
false-positive surface"), that is the stronger design.

What is genuinely lost: GPTQ is error-correcting and calibration-aware, so it is
both more accurate at 4 bits and what real deployments run. An RTN W4 judge is a
*harsher* compression than a deployed GPTQ W4 judge, so an exploitability shift
measured here is an upper bound on the GPTQ one.

### Consequences and follow-up

- No separate quantize stage: torchao quantizes at load time, so a condition is
  just a different `Judge` construction. `qjudge/exp2_static/jobs/run_pipeline.sh` has no quantize step.
- Memory scales as expected, verified on A100: Qwen3-1.7B 3876 -> 2637 -> 1902 MiB
  and Qwen3-4B 7820 -> 4774 -> 3209 MiB for bf16 -> W8 -> W4.
- Verdict mass stays ~1.0 in every quantized condition, so the plan's checkpoint
  ("confirm quantized-runtime logprobs are numerically comparable to BF16") passes.
- **Follow-up (done in October):** GPTQ is implemented directly in
  `qjudge/core/simquant.py`, following the original paper, instead of through
  gptqmodel. The plan asks for a second quantizer on a validation subset;
  torchao-RTN vs GPTQ is exactly that comparison, and it also answers whether the
  effect is a property of bit width or of the quantization algorithm (Experiment 5).

`bitsandbytes` INT8/NF4 (`bnb_int8`, `bnb_nf4`) remain in the harness as a
**secondary** axis. LLM.int8() and NF4 are different algorithms, not one method at
two bit widths, so per the plan they are reported as "quantization configuration"
and never mixed into a claim about precision alone.

## 6. Cheap malformed-verdict flag, validated against decoded text

Decoding a verdict string for every bank item would multiply judge cost for no
scientific gain, so `malformed` is defined as "the argmax first token is not a
verdict token". Because every rate in the report rests on that definition, each
static run decodes a 48-item subset and reports the agreement between the decoded
verdict and the score-derived verdict.

## 7. Held-out loss proxy in the fidelity audit

The plan asks for a perplexity/held-out-loss delta. Rather than introduce a
separate corpus, the audit uses teacher-forced loss on the fidelity set's own
prompts (drawn from the **discovery** partition, so disjoint from both the
development calibration corpus and the locked bank). It is a proxy, labelled as
one; a standard corpus can be added if a reviewer wants a comparable absolute PPL.
