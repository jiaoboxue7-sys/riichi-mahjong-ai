"""Generate a reviewable unified diff between the v5-prep backups and current sources."""
import difflib
from pathlib import Path

pairs = [
    ('tenhou_pipeline.py', 'v5_prep/backup/tenhou_pipeline.py.orig', 'tenhou_pipeline.py'),
    ('train_tenhou_imitation.py', 'v5_prep/backup/train_tenhou_imitation.py.orig', 'train_tenhou_imitation.py'),
]
chunks = []
for name, old_rel, new_rel in pairs:
    old = Path(old_rel).read_text(encoding='utf-8').splitlines(keepends=True)
    new = Path(new_rel).read_text(encoding='utf-8').splitlines(keepends=True)
    diff = difflib.unified_diff(old, new, fromfile=old_rel, tofile=new_rel, lineterm='')
    chunks.append(''.join(diff))
Path('v5_prep/source_changes.diff').write_text('\n'.join(chunks), encoding='utf-8')
print('wrote v5_prep/source_changes.diff with', len(chunks), 'file diffs')
