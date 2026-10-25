"""Add candidate counts/weight digest to newly regenerated identity dumps.

No model inference: verify every existing identity against verified shards,
then write a new file. Historical four-field dumps are never accepted.
"""
import json
from pathlib import Path

import numpy as np

from v4_statistics import provenance, write_identified


def main():
    root = Path('tenhou_data_v2')
    manifest = json.loads((root/'dataset_manifest.json').read_text('utf-8'))
    for stem in ('A_validation', 'B_validation', 'v3_test', 'B_test'):
        source = Path('v4_repair')/(stem+'_v2.npz')
        with np.load(source, allow_pickle=False) as archive:
            data = {k: archive[k] for k in archive.files}
        meta = json.loads(str(data['metadata'].item()))
        records = [r for r in manifest['games'] if r['split'] == meta['split']]
        identity, current = provenance(root, records, meta['checkpoint'], meta['split'])
        for field in ('manifest_sha256', 'checkpoint_sha256', 'encoding', 'split'):
            if meta[field] != current[field]:
                raise ValueError(f'Source provenance changed: {field}')
        for field in ('game_id', 'decision', 'label', 'kind', 'candidate_sha', 'date'):
            if not np.array_equal(data[field], identity[field]):
                raise ValueError(f'Source identity changed: {field}')
        write_identified(Path('v4_repair')/(stem+'_identified.npz'), {'predictions': data}, root,
                         records, meta['checkpoint'], meta['split'], np.asarray(meta['class_weights']))


if __name__ == '__main__':
    main()
