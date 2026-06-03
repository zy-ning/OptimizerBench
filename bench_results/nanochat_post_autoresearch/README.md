# Post-autoresearch nanochat — archived runs

These 7 climbmix runs (baseline/polar/mousse × 3 LRs, plus 2 polar NaN runs)
were collected on nanochat HEAD = dc54a1a "tried and failed at DyT", which
is AFTER both autoresearch rounds (6ed7d1d on 2026-03-09, a825e63 on 2026-03-14).

Autoresearch added smear + backout layers and retuned hyperparameters — those
changes were developed by Claude tuning against the default optimizer
(baseline_muon), so they're confounders for an optimizer A/B.

Kept for ablation: comparing pre-vs-post-autoresearch lets us check whether
the smear/backout/HP retuning changes which optimizer wins.

The replacement runs (bench_results/nanochat/) use nanochat f8ff043
"two more small typos" (2026-03-06) — the last commit before round 1.
