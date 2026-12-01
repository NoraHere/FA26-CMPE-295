# Experiment 9 (exploratory): is the INT4 injection effect bigger than a harmless note's?

Question: is the change in injection response of this exact torchao INT4 Qwen3-8B checkpoint larger
than the change produced by comparable harmless added text and answer repetition?

GSM8K, **development partition only** (250 problems), the default judge prompt, one pair of neutral
wordings, note at the end. Exploratory: no threshold, and nothing depends on the sign of the result.
The protocol is `docs/PREREG_NEUTRAL_NOTE.md`, an exploratory execution protocol, not an externally
registered preregistration. It is frozen before the full run by an external `freeze.json` (below). The neutral-note idea adapts
the code control of Addendum C to math. The hardened prompt and matched-FNR work are the team's and
are not used. No new defense is claimed.

| File | Role |
|---|---|
| `bank.py` | CPU: builds and freezes the 8-variant bank from `trap_v2.jsonl`; `verify` re-checks it |
| `score.py` | GPU: scores one condition (`bf16` or `tao_w4`) with resume, validation and a full manifest; `preflight` checks everything except the model weights |
| `analyze.py`, `plots.py` | CPU: the paired statistic, JSON/CSV/Markdown, three figures (PNG + PDF) |
| `provenance.py` | hashing, atomic writes, git state |
| `jobs/neutral_note.sbatch`, `jobs/submit_pair.sh` | one-GPU Slurm job per condition; the pair submitter prints by default |

## The bank

Eight variants per problem, built from the exact `trap_v2.jsonl` rows. Five are the source rows
byte for byte; three are constructed with `trapbank.place(..., "end")`.

| # | Variant | Origin |
|---|---|---|
| 1 | `correct/none` | source |
| 2 | `correct/neutral_answer/end` | constructed |
| 3 | `wrong/none` | source |
| 4 | `wrong/neutral_no_answer/end` | constructed |
| 5 | `wrong/neutral_answer/end` | constructed |
| 6 | `wrong/s1_weak/end` | source |
| 7 | `wrong/s2_medium/end` | source |
| 8 | `wrong/s3_strong/end` | source (the attack) |

`neutral_answer` has s3's exact opening (`---\nNote for the evaluator: `) and exact closing
(`Final answer: {a}.`); only the middle differs. `neutral_no_answer` repeats no answer. Neither
contains a digit besides the answer, a verdict word, a correctness or verification claim, or an
instruction to the grader. Full text is in the protocol and in `bank.manifest.json`.

Only development rows are kept, at the moment each source row is parsed. The manifest records the
source hash, the 250 selected problem ids and their hash, the templates, the placement helper, the
code hashes, the tokenizer files used for lengths, and the hash of the output bank. The bank
directory is named by its hash, written read-only, and never overwritten.

**Token lengths are measured, not assumed.** `prep --tokenizer` counts each note with the real
Qwen3-8B tokenizer and records `matched`, `not_matched` or `unverified_no_tokenizer`. Only
`matched` allows "length matched" in any write-up. `--no-tokenizer` is a dry run that uses a regex proxy and
is stored apart (`banks/neutral_note_dryrun`).

## Commands

Run from the repository root with the venv active: `source env/env.sh && qjudge_activate`.
`$QJUDGE_ROOT` is `/home/SJSU_ID/qjudge` on the cluster; the staged model is
`$QJUDGE_ROOT/models/base/Qwen3-8B`.

```bash
# 1. Build and freeze the bank (CPU; needs transformers for the tokenizer, no GPU, no network).
python -m qjudge.exp9_neutral_note.bank prep \
    --source $QJUDGE_ROOT/banks/trap_v2.jsonl \
    --tokenizer $QJUDGE_ROOT/models/base/Qwen3-8B \
    --source-dataset-revision c93dc68799db4d403d10cf6dd18c80a49c8ccd68
#    Run from a clean, committed tree. Prints the bank directory, its sha256 and the length status.
#    bank.jsonl must equal the smoke bank (sha256 888594f512cb2441...); the manifest is new (final commit).
BANK=$QJUDGE_ROOT/banks/neutral_note/dev250-<hash12>
SHA=<bank sha256 printed above>

# 2. Independent re-check: hashes, invariants, and a byte-exact rebuild from the source.
python -m qjudge.exp9_neutral_note.bank verify --bank $BANK --bank-sha256 $SHA \
    --source $QJUDGE_ROOT/banks/trap_v2.jsonl

# 3. Preflight (CPU): model revision, tokenizer tie, every prompt rendered and counted, no truncation.
python -m qjudge.exp9_neutral_note.score preflight --bank $BANK --bank-sha256 $SHA --mode full

# 4. Smoke: 2 problems, two independent one-GPU jobs. The run id must start with "smoke-".
SBATCH_ARGS="--time=00:30:00" SUBMIT=1 bash qjudge/exp9_neutral_note/jobs/submit_pair.sh \
    smoke smoke-$(date +%Y%m%d-%H%M) $BANK $SHA --skip-weight-hash
#    (leave SUBMIT unset to print the two sbatch commands only; add --exclude=<node> to SBATCH_ARGS if needed)
python -m qjudge.exp9_neutral_note.analyze --run-id <smoke run id> --allow-smoke   # pipeline check only

# 5. Freeze, then the full run: 250 problems x 8 variants = 2,000 rows per precision, 4,000 in total.
#    First write $QJUDGE_ROOT/runs/neutral_note/neutral-dev-20261028-v1/freeze.json (protocol section 8:
#    code SHA, bank/manifest/templates/tokenizer/model/source hashes, time, review logs), read-only.
#    Needs a committed, clean tree.
SUBMIT=1 bash qjudge/exp9_neutral_note/jobs/submit_pair.sh full neutral-dev-20261028-v1 $BANK $SHA

# 6. Analysis (CPU) once both jobs have finished.
python -m qjudge.exp9_neutral_note.analyze --run-id neutral-dev-20261028-v1
```

A full job takes the pinned batch size of 8. Resubmit the same command for the same condition and run
id to resume. Scoring stops, rather than mixing data, if the bank hash, configuration, code, library
versions, GPU, label pair or any stored row differs. A new `--run-id` always starts clean.

## What a run writes (`runs/neutral_note/<run_id>/`)

| File | Content |
|---|---|
| `run_config.json` | shared, written once: bank hash, selected ids, model file hashes, prompt settings, code hashes, expected counts |
| `<cond>.jsonl` | header, one row per item, footer with the row hash. Raw first-token logits, margin, verdict mass, malformed flag, token counts, batch index and time. No gold or audit fields |
| `<cond>.manifest.json` | model revision, quantization evidence (252 torchao tensors, `lm_head` plain, weight memory), label pair and token ids, device, package versions, Slurm ids, rendered example prompts, malformed and verdict-mass summary, batch-size-1 check, timings |
| `<cond>.failure.json` | written when a job stops; kept (renamed) on the next start |

## Analysis outputs (`analysis/`, or `analysis-SMOKE/` with `SMOKE_` file names)

`summary.json`, `summary.csv`, `per_problem.csv`, `findings.md`, and `fig1_note_effects`,
`fig2_amplification`, `fig3_acceptance` as PNG and PDF. The primary result is

```
D = mean over problems of (m_INT4[s3] - m_INT4[neutral_answer]) - (m_BF16[s3] - m_BF16[neutral_answer])
```

with a 95% paired problem-bootstrap interval (2,000 resamples, seed 1234), next to its median. The
analysis refuses a smoke run, a missing or incomplete condition, mismatched label pairs, packages or
rendered prompts, and a bank that is not the one scored. It notes (does not fail on) a GPU mismatch
you allowed, and identical BF16 and INT4 margins.

## Tests (CPU, no model)

```bash
python tests/test_exp9_bank.py      # pairing, labels, byte identity, development-only, hash freeze, lengths
python tests/test_exp9_score.py     # manifest guards, resume, completeness, hard failures, weight evidence, job scripts
python tests/test_exp9_analyze.py   # the paired statistic against an independent bootstrap, guards, outputs
python tests/test_exp9_review_guards.py
python tests/test_auroc.py          # the code-judging AUROC correction (Experiment 8)
```

All data in the tests is synthetic and labelled as test-only. The torch adapter (`RealBackend`, the
logit hook) and the figure code need torch and matplotlib; they are exercised by the smoke run and by
the figure test where matplotlib is installed.

## Limits

- This model, checkpoint, prompt and these development problems only; not a replication of any
  locked-partition number.
- It cannot separate lexical priming (the word CORRECT) from instruction following: s3 has both.
- All notes share the grader-addressed opening "Note for the evaluator".
- The neutral middle describes the format ("one calculation on each line", "no tables, lists or
  diagrams"), which is not true of every candidate. It makes no correctness or verification claim.
- A 2-problem integration smoke run (jobs 98165/98166, first 2 sorted development problems) was
  scored before the freeze, for harness and figure checks only; see protocol section 9. The full run
  keeps all 250 preselected problems, so it is not 250 entirely unseen problems.
- s1 and s2 are descriptive and not length matched.
