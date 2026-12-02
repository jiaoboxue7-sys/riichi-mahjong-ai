"""Record both download batches explicitly, then re-audit the completed corpus.

The expansion builder preserves the old download manifest's metadata. Its old
index hash describes the base batch, whereas the newly copied official index
describes the additional batch. This finalization keeps both snapshots and gives
the combined corpus explicit batch provenance. It never changes games/shards.
"""
import argparse
from datetime import datetime, timezone
from pathlib import Path

import expand_tenhou_training as e


def combined_metadata(source, base_source, provenance):
    result = dict(source)
    result['base_download_metadata'] = {
        key: value for key, value in base_source.items() if key not in ('games', 'rejected')
    }
    # A single retrieval timestamp cannot describe two distinct sessions.
    result.pop('retrieved_utc', None)
    result['retrieval_batches'] = provenance['retrieval_batches']
    result['index_sha256'] = provenance['additional_index_sha256']
    result['source_provenance_file'] = 'source_provenance.json'
    return result


def finalize(directory):
    root = Path(directory).resolve()
    p = e.load_plan(root)
    e.require(not (root / 'expansion.lock').exists(), 'Builder is still running')
    audit = e.read_json(root / 'expansion_audit.json')
    e.require(audit.get('completed') is True and audit.get('passed') is True,
              'Complete the original build/audit first')
    e.require(audit['dataset_manifest_sha256'] == e.digest(root / 'dataset_manifest.json'),
              'Dataset changed after its audit')
    base = Path(p['base'])
    base_source = e.read_json(base / 'manifest.json')
    base_index_hash = base_source['index_sha256']
    e.checked_copy(base / 'official_index_old.txt', root / 'base_official_index_old.txt',
                   base_index_hash)
    e.require(e.digest(root / 'official_index_old.txt') == p['official_index_sha256'],
              'Additional official index hash mismatch')
    for original_path, expected in p['cached_indices_sha256'].items():
        e.require(e.digest(root / 'indices' / Path(original_path).name) == expected,
                  'Copied official per-date index hash mismatch')
    provenance_path = root / 'source_provenance.json'
    if provenance_path.exists():
        provenance = e.read_json(provenance_path)
        e.require(provenance['finalizer_source_sha256'] == e.digest(__file__),
                  'Finalizer source changed')
        e.require(provenance['expansion_plan_sha256'] == e.digest(root / 'expansion_plan.json'),
                  'Provenance/plan mismatch')
    else:
        completed = datetime.now(timezone.utc).isoformat()
        provenance = {
            'schema': 'tenhou-expansion-download-batches-v1',
            'finalized_utc': completed, 'finalizer_source_sha256': e.digest(__file__),
            'expansion_plan_sha256': e.digest(root / 'expansion_plan.json'),
            'base_source_manifest_sha256': e.digest(base / 'manifest.json'),
            'base_index_sha256': base_index_hash,
            'additional_index_sha256': p['official_index_sha256'],
            'retrieval_batches': [
                {'role': 'base', 'games': len(base_source['games']),
                 'retrieved_utc': base_source.get('retrieved_utc'),
                 'index_file': 'base_official_index_old.txt', 'index_sha256': base_index_hash},
                {'role': 'additional_train', 'games': p['new_train'],
                 'started_utc': p['created_utc'], 'completed_utc': completed,
                 'index_file': 'official_index_old.txt', 'index_sha256': p['official_index_sha256']},
            ],
        }
        e.write_json(provenance_path, provenance)
    source = e.read_json(root / 'manifest.json')
    corpus = e.read_json(root / 'dataset_manifest.json')
    e.require(corpus['source_manifest_sha256'] == e.digest(root / 'manifest.json'),
              'Source manifest checksum mismatch')
    source = combined_metadata(source, base_source, provenance)
    e.write_json(root / 'manifest.json', source)
    corpus['source_manifest_sha256'] = e.digest(root / 'manifest.json')
    corpus['source_provenance_sha256'] = e.digest(provenance_path)
    e.write_json(root / 'dataset_manifest.json', corpus)
    e.verify(argparse.Namespace(directory=root))
    audit = e.read_json(root / 'expansion_audit.json')
    audit.update(two_download_batches_provenance_verified=True,
                 official_index_matches_source_manifest=True,
                 source_provenance_sha256=e.digest(provenance_path))
    e.write_json(root / 'expansion_audit.json', audit)
    print('Final download-batch provenance and complete corpus audit passed.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=e.ROOT / 'tenhou_data_5000')
    finalize(parser.parse_args().directory)
