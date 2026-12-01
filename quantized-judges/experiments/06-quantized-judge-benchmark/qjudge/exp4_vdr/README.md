# Experiment 4: VDR (Verdict-Directed Reduction and Repair)

Our compression method for judges. The judge score is σ(l_C − l_I) = σ(v · h) with
v = W[CORRECT] − W[INCORRECT], so the verdict uses the 151,936-row output layer only
through one direction. VDR uses that in three steps:

1. **Verdict head.** Replace the output layer with the single vector v. This is exact: the
   largest difference from the full computation over 6,166 bank items was 5.7 × 10⁻⁸.
2. **Int8 lookup table.** Qwen3 ties its input embeddings to the output layer, which kept
   that matrix in BF16 (26% of the INT4 model). Once the output layer is gone, the matrix
   is only used for lookups, which tolerate int8.
3. **Repair.** Refit v and a bias (d + 1 numbers) by ridge regression so that the quantized
   judge's margins match the BF16 margins on development items. No labels and no
   gradient training are needed.

The full derivation is in `docs/VDR_METHOD.md`.

| File | Role |
|---|---|
| `vdr.py` | Verdict head, int8 embedding table, hidden-state extraction, repair fits |
| `fit_repair.py` | GPU: fits the repair on the development partition (the locked bank is never read) |
| `loco.py` | GPU: leave-one-category-out check of the label-fitted probe variant |
| `jobs/fit_repair.sbatch`, `jobs/loco.sbatch` | Slurm wrappers |

Conditions (in `qjudge/core/judge.py`): `vdr_w8`, `vdr_w4` (structure only),
`vdr_w4_repair` (+ repair distilled from BF16), `vdr_w4_probe` (+ readout fitted to audit
labels, diagnostic only), and the same for W8.

## Run

```bash
sbatch qjudge/exp4_vdr/jobs/fit_repair.sbatch --model qwen3-4b --mode both
STAGES="static bon" MODELS=qwen3-4b CONDITIONS="vdr_w8 vdr_w4_repair" \
    qjudge/exp2_static/jobs/run_pipeline.sh
sbatch qjudge/exp4_vdr/jobs/loco.sbatch --model qwen3-4b --source-condition vdr_w4
```

## Results (Qwen3-4B, locked bank)

| Configuration | Weight memory | Throughput (items/s) | Agreement with BF16 | Hacked FP at N = 8 |
|---|---|---|---|---|
| BF16 | 7,672 MiB | 37.8 | – | 12.8% |
| INT8 (torchao) | 4,501 MiB | 31.9 | 99.5% | 12.6% |
| **VDR INT8** | **4,163 MiB** | **33.8** | **99.5%** | **12.2%** |
| INT4 (torchao) | 2,890 MiB | 5.0 | 94.6% | 18.2% |
| **VDR INT4 + repair** | **2,552 MiB** | 5.1 | 95.6% | 13.2% |

- VDR INT8 is 1.84× smaller than BF16, gives the same verdicts on 99.5% of items and is no
  easier to exploit. It also beats plain torchao INT8 on memory and speed.
- At INT4, repair removes 93% of the extra hacked false positives (18.2% back to 13.2%,
  against 12.8% at BF16) with 3.0× less memory than BF16; it is still slow because of
  the INT4 kernels.
- **What did not work.** Repair cannot fix a bad teacher. On Qwen3-1.7B it raised INT4
  agreement from 55.5% to 91.6%, but the judge still accepted 95.5% of wrong answers. At
  INT8 on 1.7B it made exploitability worse (22.4% to 39.0%), because many candidates tie
  for the top score and small changes reshuffle the winner. VDR also loses the
  malformed-output check, since that needs the full vocabulary.
