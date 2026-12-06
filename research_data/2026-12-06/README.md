# Riichi mahjong experiment results

This folder contains summaries and match-level weight statistics from experiments underlying the manuscript "State-Dependent Outcome Weighting in Four-Player Riichi Mahjong".

- initial_intervals.json contains bootstrap intervals for the initial paired comparison.
- replication_intervals.json and replication_report.json contain results for the independent-wall replication.
- fixed_checkpoint_intervals.json and fixed_checkpoint_report.json summarize the fixed-checkpoint dynamic-versus-prior tournament.
- replay_ablation.json summarizes the replay decision comparison.
- weight_distribution.csv contains per-match weight summaries used for the weight analysis.

The JSON summaries do not include all raw per-decision traces, model checkpoints, or third-party training datasets. A positive rank difference denotes a worse mean rank for the candidate when the comparison is candidate minus reference. Consult each file for its own comparison and confidence interval definitions.
