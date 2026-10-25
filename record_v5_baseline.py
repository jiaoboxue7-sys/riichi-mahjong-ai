"""Record environment, available memory and protected-artifact hashes for the v5 prep baseline.

Read-only: never writes, never scores. Output is v5_prep/baseline.json.
"""
import ctypes
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path('.').resolve()


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [('dwLength', ctypes.c_uint32), ('dwMemoryLoad', ctypes.c_uint32),
                ('ullTotalPhys', ctypes.c_uint64), ('ullAvailPhys', ctypes.c_uint64),
                ('ullTotalPageFile', ctypes.c_uint64), ('ullAvailPageFile', ctypes.c_uint64),
                ('ullTotalVirtual', ctypes.c_uint64), ('ullAvailVirtual', ctypes.c_uint64),
                ('ullAvailExtendedVirtual', ctypes.c_uint64)]


def memory():
    status = MEMORYSTATUSEX()
    status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return {'total_phys_bytes': status.ullTotalPhys, 'avail_phys_bytes': status.ullAvailPhys,
            'load_percent': status.dwMemoryLoad}


PROTECTED = [
    'tenhou_imitation_v2/best.pth',
    'tenhou_imitation_v3/best.pth',
    'tenhou_imitation_v4_A/best.pth',
    'tenhou_imitation_v4_B/best.pth',
    'tenhou_imitation_v3/initial.pth',
    'tenhou_imitation_v3/last.pth',
    'tenhou_data_v2/dataset_manifest.json',
    'tenhou_data_v2/manifest.json',
    'tenhou_imitation_v2/report.json',
    'tenhou_imitation_v3/report.json',
    'tenhou_imitation_v4_A/report.json',
    'tenhou_imitation_v4_B/report.json',
    'tenhou_data_v2/raw',
]

result = {
    'python': sys.version.split()[0],
    'executable': sys.executable,
    'torch': torch.__version__,
    'cuda_available': torch.cuda.is_available(),
    'cuda_version': getattr(torch.version, 'cuda', None),
    'numpy': np.__version__,
    'platform': platform.platform(),
    'memory': memory(),
    'protected_sha256': {},
    'missing': [],
}
for rel in PROTECTED:
    path = ROOT / rel
    if path.is_file():
        result['protected_sha256'][rel] = sha256(path)
    elif path.is_dir():
        result['protected_sha256'][rel] = 'directory'
    else:
        result['missing'].append(rel)

out = ROOT / 'v5_prep'
out.mkdir(exist_ok=True)
(out / 'baseline.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
print(json.dumps({'memory': result['memory'], 'torch': result['torch'],
                  'cuda': result['cuda_available'], 'protected': len(result['protected_sha256']),
                  'missing': result['missing']}, indent=2))
