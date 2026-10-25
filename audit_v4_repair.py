"""Read-only inventory and pre-edit CPU data-pipeline profile; never trains."""
import ctypes
import hashlib
import json
from pathlib import Path
import platform
import shutil
import sys
import time

import numpy as np
import torch


OUT = Path('v4_repair')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def memory():
    class Status(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [
            (name, ctypes.c_ulonglong) for name in
            ('total', 'available', 'page_total', 'page_available', 'virtual_total', 'virtual_available', 'extended')]
    status = Status()
    status.length = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise ctypes.WinError()
    return {'physical_total_bytes': status.total, 'physical_available_bytes': status.available}


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/'integrity_before.json').exists():
        raise SystemExit('baseline already exists; refusing to overwrite')
    manifest = json.loads(Path('tenhou_data_v2/dataset_manifest.json').read_text('utf-8'))
    protected = list(Path('.').glob('**/*.pth')) + list(Path('tenhou_data_v2').glob('**/*'))
    protected += list(Path('.').glob('v4_*.json'))
    protected += [p for d in ('tenhou_imitation_v3', 'tenhou_imitation_v4_A', 'tenhou_imitation_v4_B', 'v4_baseline')
                  for p in Path(d).glob('*') if p.is_file()]
    hashes = {str(p): sha256(p) for p in sorted(set(protected)) if p.is_file()}
    (OUT/'integrity_before.json').write_text(json.dumps(hashes, indent=2), 'utf-8')
    backup = OUT/'original_sources'
    backup.mkdir()
    for name in ('train_tenhou_imitation.py', 'compare_runs.py', 'dump_predictions.py',
                 'V4_RESULTS.md', 'RUNBOOK_V4.md', 'TRAINING_PLAN_v4.md'):
        shutil.copy2(name, backup/name)
    inventory = {'python': sys.version, 'executable': sys.executable, 'platform': platform.platform(),
                 'torch': torch.__version__, 'numpy': np.__version__, 'cuda': torch.cuda.is_available(),
                 'memory': memory(), 'runs': {}}
    if torch.cuda.is_available():
        prop = torch.cuda.get_device_properties(0)
        inventory['gpu'] = {'name': prop.name, 'total_memory': prop.total_memory}
    for name in ('tenhou_imitation_v3', 'tenhou_imitation_v4_A', 'tenhou_imitation_v4_B'):
        report = json.loads((Path(name)/'report.json').read_text('utf-8'))
        inventory['runs'][name] = {key: report[key] for key in
                                   ('config', 'best_epoch', 'epochs_completed', 'elapsed_seconds')}
    inventory['first_record'] = manifest['games'][0]
    inventory['dates_by_split'] = {s: sorted({r['id'][:8] for r in manifest['games'] if r['split'] == s})
                                   for s in ('train', 'validation', 'test')}
    (OUT/'inventory.json').write_text(json.dumps(inventory, indent=2), 'utf-8')
    from train_tenhou_imitation import load_shard, shard_items
    from full_policy import collate
    records = [r for r in manifest['games'] if r['split'] == 'train'][:64]
    stages = dict(read_decompress=0., objects=0., shuffle=0., collate=0.)
    raw_bytes = samples = batches = 0
    rng = np.random.default_rng(20261020)
    started = time.perf_counter()
    for start in range(0, len(records), 8):
        items = []
        for record in records[start:start+8]:
            t = time.perf_counter()
            data = load_shard(Path('tenhou_data_v2/shards')/(record['id']+'.npz'))
            stages['read_decompress'] += time.perf_counter()-t
            raw_bytes += sum(x.nbytes for x in data.values())
            t = time.perf_counter()
            items.extend(shard_items(data))
            stages['objects'] += time.perf_counter()-t
        t = time.perf_counter()
        rng.shuffle(items)
        stages['shuffle'] += time.perf_counter()-t
        for offset in range(0, len(items), 256):
            t = time.perf_counter()
            rows = items[offset:offset+256]
            collate([x[0] for x in rows])
            torch.tensor([x[1] for x in rows]); torch.tensor([x[2] for x in rows])
            stages['collate'] += time.perf_counter()-t
            samples += len(rows)
            batches += 1
    result = {'matches': len(records), 'samples': samples, 'batches': batches,
              'seconds': time.perf_counter()-started, 'stages_seconds': stages,
              'raw_array_bytes': raw_bytes,
              'estimated_train_raw_bytes': raw_bytes * 1890 / len(records),
              'os_cache': 'uncontrolled; no system cache flush', 'threads': torch.get_num_threads()}
    (OUT/'profile_before.json').write_text(json.dumps(result, indent=2), 'utf-8')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
