# Riichi Mahjong AI

PyTorch research code for four-player riichi mahjong. Train decision policies from Tenhou logs, combine score and placement rewards with PPO, and measure policy changes in complete matches. The repository includes a public-information Transformer, belief search over hidden tiles, and evaluators that share wall seeds across policies.

## Experimental results

**Paired replication.** The initial evaluation used **1,536 matched games per comparison**. The independent replication covered **12,288 matched games** across two conditions, **6,144 each**. See the [initial intervals](research_data/2026-12-06/initial_intervals.json) and [replication report](research_data/2026-12-06/replication_report.json).

**Policy sensitivity.** The fixed `β = 2` P0 analysis produced a **2.32%** overall flip rate (1,322 of 56,995 decisions). In the separate `E7A` Phoenix Mortal subgroup, the learned policy changed **2.37%** of actions relative to fixed `β = 2`. The median prior logit margin was **2.721** across 6,602 states and **0.129** among the 152 decisions that flipped. At `β = 2` in the South round, the flip rate was **2.80%** when chasing and **1.89%** when leading. See the [margin summary](research_data/2026-12-09/p0_margins_summary.json) and [South-round analysis](research_data/2026-12-09/p0_south_bootstrap.json).

**State-dependent fusion.** The table reports paired differences against `E5` with fixed `β = 2`. Negative `Δ mean rank` indicates better placement; negative `Δ deal-in` indicates fewer deal-ins. Brackets give 95% paired confidence intervals.

| Variant | Δ mean rank | Δ points per match | Δ deal-in (percentage points) |
| --- | ---: | ---: | ---: |
| `E7A` | −0.0202 [−0.0872, +0.0462] | +670.9 [−258.1, +1,596.6] | −0.457 [−1.089, +0.173] |
| `E7B` | 0.0000 [−0.0716, +0.0710] | +13.5 [−965.5, +998.5] | −0.919 [−1.534, −0.314] |
| `E7C` | −0.0221 [−0.0924, +0.0456] | −113.9 [−1,128.5, +898.6] | +0.791 [+0.168, +1.411] |

The three placement intervals include zero. `E7B` and `E7C` move deal-in rates in opposite directions. See the [paired evaluation](research_data/2026-12-09/table2_paired_summary.json) and [direct E7C–E7B comparison](research_data/2026-12-09/e7c_vs_e7b_summary.json).

**Median-margin intervention.** In the online same-checkpoint comparison, intact `E7C` minus median-substituted `E7C` gives **−0.0033** mean rank (95% CI [−0.0091, +0.0026]). Median substitution changes **0.007%** of actions in the separate offline probe. See the [online intervention](research_data/2026-12-09/e7c_margin_median_online_summary.json) and [offline probe](research_data/2026-12-09/e7_offline_behavior_margin_summary.json).

**Discard safety.** The counterfactual discard-safety head records **71.77%** within-state pairwise ranking accuracy and a **0.0199** calibrated Brier score on local validation. The [training script](train_e1b.py) defines the ranking and calibration metrics.

## Experimental scope

- Each `E7` repeat uses **640 PPO training matches** across 40 updates, with a **0.01** target KL for guarded updates. The `E7C` gate uses **318 inputs** to set the fusion strength `β_φ(o)`.
- The `E7` comparison uses **1,536 matched games per variant** against `E5` across four opponent lineups: `two_mortal`, `phoenix_mortal`, `kobalab_manue`, and `cautious_calling`.
- Paired evaluation holds wall seeds and seat rotation fixed. The [replication intervals](research_data/2026-12-06/replication_intervals.json) use **20,000 paired bootstrap draws** over shared-wall seed clusters.

## Repository structure

| Component | Entry points |
| --- | --- |
| V6 public-information policy | [Policy](v6_policy.py), [public context](v6_public_context.py), [trainer](train_v6.py), and [held-out evaluator](evaluate_v6.py) |
| Reward fusion and PPO | [Timed PPO trainer](train_v6_external_timed.py), [adaptive fusion trainer](train_adaptive_beta.py), [E7 evaluation](evaluate_e7.py), and [median-margin intervention](evaluate_e7c_margin_ablation.py) |
| V7 belief search | [Belief sampler](v7_belief_sampler.py), [MIBS agent](v7_mibs.py), and [shared-wall Pareto evaluator](evaluate_v7_pareto.py) |
| V8 inference and search | [Fast inference](v8_fast_inference.py), [sequential search](v8_sequential_mibs.py), [resumable arena](evaluate_v8_arena.py), and [counterfactual evaluator](evaluate_v8_ablation_cf.py) |
| External opponents | [Mortal adapter](mortal_bridge.py) and [opponent adapters](external_opponents.py) |
| Verification | [Tests](tests/) |

## Quick start

Use Python with NumPy and a PyTorch build for your CPU or CUDA runtime. The [match requirements](requirements-match.txt) pin the simulator to `riichienv==0.4.10`.

```powershell
python -m pip install numpy -r requirements-match.txt
python train_v6.py --help
python evaluate_v6.py --help
python train_v6_external_timed.py --help
python evaluate_v7_pareto.py --help
python evaluate_v8_arena.py --help
```

Provide the datasets, checkpoints, and external opponent assets required by the chosen entry point. The timed PPO trainer selects `mixed`, `terminal`, or `adaptive` actor targets with `--advantage`. The V8 arena selects opponents with `--table` and policy arms with `--arms`; `--resume` reads the saved run configuration and skips completed wall seeds.

## Reproducibility

See the [experiment evidence and reproduction index](REPRODUCIBILITY.md) for the versioned protocols, available result summaries, exact reproduction prerequisites, and data/checkpoint limitations.
