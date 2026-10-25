# A/B preparation only

No training, optimization or model inference was run.

Training games: 1890; decisions: 1174080.
A follows the original eight-game shuffle and augmentation RNG. B preserves the same kind/date at every slot.
The effective 30.0% share may be smaller because unsupported/sparse cells fall back to A.
No existing trainer accepts this index format yet; implement and equivalence-test its index loader before any training.

## Dry-run audits

| Seed | Epoch | Steps | B boost | B unique | Max repeat |
|---|---|---|---|---|---|
| 20261025 | 1 | 4707 | 29.95% | 921378 | 3 |
| 20261025 | 2 | 4705 | 29.95% | 921533 | 3 |
| 20261026 | 1 | 4705 | 29.95% | 921460 | 3 |
| 20261026 | 2 | 4703 | 29.95% | 921651 | 3 |
| 20261027 | 1 | 4709 | 29.95% | 921522 | 3 |
| 20261027 | 2 | 4699 | 29.95% | 921398 | 3 |
