# Frozen v6 public-input references

- Main reference: `reference_epoch17.pth` (epoch 17, minimum ordinary validation NLL).
- Comparison: `comparison_epoch18.pth` (epoch 18, maximum discard-tile accuracy).

| Role | Epoch | Ordinary NLL | Discard-tile accuracy | Riichi recall |
| --- | ---: | ---: | ---: | ---: |
| Main reference | 17 | 0.5272939017 | 23235 / 30446 = 76.31544% | 81.37045% |
| Comparison | 18 | 0.5321872582 | 23252 / 30446 = 76.37128% | 76.44540% |

Both checkpoints are diagnostic candidates and fail the riichi-recall guardrail.
The source run completed 40 epochs, but the copied tensors come from the selected epochs.
The optimizer was reset after epoch 9; this was not an exact uninterrupted run.

Original checkpoints remain unchanged. The copies are byte-identical to the source
hashes in the finalized report. `freeze_manifest.json` records source paths,
SHA256 hashes, metrics, update counters, and comparison limitations.
`source_config.json`, `source_history.json`, and `source_report.json` preserve the evidence.
All files in this folder carry the Windows read-only attribute to reduce accidental overwrites.

Use these as fixed references for future experiments, not as a claim of acceptance
or improved game strength. The local-game default is unchanged. The public-input
reference is not the separate baseline-feature control required to attribute feature effects.
