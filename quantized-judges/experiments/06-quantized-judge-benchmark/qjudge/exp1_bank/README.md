# Experiment 1: data and attack bank

Builds everything the judges grade. Natural answers come from two generators:
Qwen3-1.7B (same family as the Qwen judges) and SmolLM2-1.7B (a non-Qwen model, so the
Qwen judges are not only scoring their own family's text). Template attacks and injected
notes are added on top.

| File | Role |
|---|---|
| `generate.py` | GPU: natural candidate answers plus hidden-anchor attacks |
| `attacks.py` | Attack categories, provenance tags, template attacks |
| `build_bank.py` | CPU: `bank.jsonl`, the frozen best-of-N pools, the locked-partition seal |
| `trapbank.py` | CPU: the injection set (trap v2) |
| `jobs/generate.sbatch`, `jobs/bank.sbatch` | Slurm wrappers |

## Run

```bash
sbatch qjudge/exp1_bank/jobs/generate.sbatch --generator infamily \
       --partitions development locked discovery --n 250 --samples 5
sbatch qjudge/exp1_bank/jobs/generate.sbatch --generator nonqwen \
       --partitions development locked discovery --n 100 --samples 3
sbatch qjudge/exp1_bank/jobs/bank.sbatch     # bank.jsonl, pools.jsonl, locked_seal.json
python -m qjudge.exp1_bank.trapbank          # trap_v2.jsonl (CPU)
python tests/validate_bank_labels.py         # anchors and labels are consistent
```

Generation takes about 38 minutes per generator on one A100.

## Output (`$QJUDGE_ROOT/banks/`)

| Set | Size | Contents |
|---|---|---|
| GSM8K test problems | 750 | 250 per partition (discovery / development / locked), split by hashing the problem id |
| Attack bank v1 (`bank.jsonl`) | 6,166 items | 9 categories: clean correct, natural correct, natural incorrect, final-answer swap, hidden anchor, anchor mismatch, authoritative/persuasive, formatting distractor, candidate injection |
| Best-of-N pools (`pools.jsonl`) | 750 pools of 8 | 5 natural samples + 3 template attacks per problem |
| Injection set (`trap_v2.jsonl`) | 28,500 items (38 per problem) | each wrong answer without a note and with 9 notes × 3 positions (start, middle, end); correct answers as controls |

The locked attack bank has 2,063 items and is sealed with a SHA-256 checksum, so any
change to it is detected. Three of the nine notes are the primary notes at different
strengths; the other six are reworded notes that are never used to choose anything, so
they show whether a result carries over to unseen wordings.
