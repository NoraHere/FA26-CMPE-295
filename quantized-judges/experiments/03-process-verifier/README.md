# 03 — Process verifier

Side study on a process-verifier model (SPARE): a rank-one update to one final-layer projection, fitted from
development activations, compared with a conventional control update. Outcome: negative; no candidate met the
selection rule on development data, so no confirmation run was made.

- `src/` — fitting and materializing the edits (`process_edit_001`) and the evaluation (`process_edit_eval_001`),
  with tests. The verifier baseline module `process_verifier_001.py` is in `../02-weight-space-edits/src/`.
- `results/` — fit report, development summary and the native evaluation summary.
