# Adaptive fusion strength and margin-ablation experiment results (2026-12-09)

This folder contains summary statistics for the P0 margin/South diagnostics and the E7 adaptive fusion strength and margin-input ablation experiments underlying the manuscript "State-Dependent Outcome Weighting in Four-Player Riichi Mahjong".

- `p0_margins_summary.json`: Prior top-two logit margin, deficit, and gate-shift quantiles on the P0 fixed-checkpoint sample.
- `p0_south_bootstrap.json`: Stratified four-seat wall-block bootstrap intervals for South-round chasing versus leading flip rates at β = 2 and β = 1.
- `table2_paired_summary.json`: Unified 20,000-draw paired bootstrap summaries for all five contrasts in Table II (`E7A − E5`, `E7B − E5`, `E7C − E5`, `E7C − E7B`, and `E7C intact − median`).
- `e7_offline_behavior_margin_summary.json`: Pooled offline replay diagnostics across 576 matches (85,711 states) for `E7A`, `E7B`, and `E7C`, including situational `β(o)` distributions, correlations, flip rates, paired legal-ron counts, and same-checkpoint margin interventions.
- `e7c_vs_e7b_summary.json`: Table-stratified shared-wall cluster bootstrap summary (128 clusters, 1,536 matches) and shared-state head-to-head replay audit for `E7C − E7B`.
- `e7c_margin_median_online_summary.json`: Stratified disjoint-wall bootstrap summary (384 four-seat blocks, 1,536 matches) for the within-checkpoint online margin ablation (`E7C intact` vs. `E7C margin-median`).

Raw per-decision traces, model checkpoints, and third-party datasets are omitted from the repository. Negative mean-rank and deal-in-rate differences favor the first (candidate) policy.
