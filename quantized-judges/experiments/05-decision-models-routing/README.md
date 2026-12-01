# 05 — Decision models and routing

Question: can a small decision model decide when to send a request to a larger model instead of the 4-bit
3B judge?

- `router_pilot/` — Vela-2.0-0.8B routing between the BF16 and the 4-bit 3B judge. See `RESULTS.md`.
- `capability_panel/` — a synthetic 500-problem panel (25 template families, generator and validator included);
  `run1/` scores the 3B judges and the routers, `run2/` adds Qwen3-8B as the larger model.

Main numbers (run 2, 400 judging requests): GLiNER router 249 correct with 85 escalations, +2.5 points over
random escalation (95% interval 0.4 to 4.7); Vela +0.2 points (interval -2.4 to 2.8). A rule that simply
escalates the longest prompts does about as well, so the routers add little here.

Model sources are listed in `/REFERENCES.md`; the router model code itself is not copied into this repository.
