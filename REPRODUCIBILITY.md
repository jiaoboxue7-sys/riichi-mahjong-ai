# Reproducibility and evidence

This index distinguishes published repository contents from the additional inputs needed to reproduce the experiments. It does not assert that a fresh clone contains a complete runnable experiment.

## Existing evidence

| Research component | Code and protocol | Archived result |
| --- | --- | --- |
| Supervised policy and public-information encoding | [Training](train_v6.py), [evaluation](evaluate_v6.py), [context builder](build_v6_public_context.py), [public-context notes](v6_20261030/PUBLIC_CONTEXT_README.md) | [Training environment](v6_20261030/environment.json), [frozen data manifest](v6_20261030/frozen_public_5000_20261102/freeze_manifest.json) |
| Outcome weighting and fixed-checkpoint comparison | [PPO trainer](train_v6_external_timed.py), [paired evaluator](evaluate_e45_6144.py), [frozen evaluator](evaluate_e45_frozen.py) | [Initial and independent-wall results, fixed-checkpoint contrasts and replay ablation](research_data/2026-12-06/README.md) |
| Adaptive fusion and margin sensitivity | [Adaptive trainer](train_adaptive_beta.py), [E7 evaluation](evaluate_e7.py), [P0 analysis](analyze_p0_margins.py), [margin interventions](evaluate_e7c_margin_ablation.py), [direct comparison](evaluate_e7c_vs_e7b.py) | [P0/South diagnostics, E7 paired intervals and ablations](research_data/2026-12-09/README.md) |
| Search and engineering | [Belief sampler](v7_belief_sampler.py), [MIBS](v7_mibs.py), [sequential search](v8_sequential_mibs.py), [arena evaluator](evaluate_v8_arena.py) | [Regression tests](tests/) |

Earlier experimental designs are retained as historical protocol evidence, especially [ablation protocol](EXPERIMENT_PLAN_REVIEW_v1.md), [v4 preregistration and dated correction](TRAINING_PLAN_v4.md), [v4 outcome report](V4_RESULTS.md) and [v4 runbook](RUNBOOK_V4.md). They are not an announcement of future work.

## Inputs and exact reproduction

- [Match requirements](requirements-match.txt) and a compatible PyTorch installation are needed. The simulator version is pinned in the requirements file.
- Training and full-match reproduction also require the correct dataset version, preprocessing, train/development/test split, seeds, checkpoint selection, opponent versions and evaluation configuration. External opponents and third-party datasets are not bundled.
- The checked context manifest and per-game receipts support cache identity and verification; they do not replace raw training records or model weights. The context builder generates and verifies that cache using the appropriate source data. See the public-context notes for its entry points.
- Keep candidate/reference policy identity, wall seed and seat rotation pairing, metrics and bootstrap grouping fixed. Report signed contrasts and uncertainty instead of treating small point estimates as demonstrated gains.
- The result files provide evidence and summaries for the already reported comparisons. They are not a substitute for raw paired observations or the exact checkpoints required to independently regenerate every table.
- The optional literature collector requires an independently installed downloader and the environment variable `NATURE_DOWNLOADER_CLI` pointing to its `batch_download.mjs`. It is not required for model or experiment execution.

## Citation

The existing research snapshot has [DOI 10.5281/zenodo.24950260](https://doi.org/10.5281/zenodo.24950260). Use versioned artifacts when citing; the current working branch can evolve independently of that snapshot. Public availability does not grant permission to redistribute third-party models, data or publications.
