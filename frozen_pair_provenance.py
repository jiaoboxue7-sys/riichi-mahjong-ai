"""Hash actual local evaluation dependencies rather than unrelated workspace files."""
import hashlib
from pathlib import Path
import sys


def source_hashes(root, entrypoint, rules_file, modules=None):
    root = Path(root).resolve()
    paths = {Path(entrypoint).resolve(), Path(rules_file).resolve()}
    modules = sys.modules if modules is None else modules
    for module in list(modules.values()):
        filename = getattr(module, '__file__', None)
        if not isinstance(filename, str):
            continue
        # PyTorch exposes synthetic modules with names such as '_classes.py'.
        # Real imports in this Python runtime have absolute file paths.
        if not Path(filename).is_absolute():
            continue
        path = Path(filename).resolve()
        if path.suffix not in ('.py', '.pyc') or not path.is_relative_to(root):
            continue
        # Installed third-party libraries have their versions recorded separately.
        if '.test_deps' not in path.relative_to(root).parts:
            paths.add(path)
    # Missing real dependencies still fail explicitly; no blanket skip-on-missing.
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(paths)}
