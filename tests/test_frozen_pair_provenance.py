from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from frozen_pair_provenance import source_hashes


class SourceTrackingTests(unittest.TestCase):
    def test_unrelated_deleted_file_does_not_affect_dependency_hashes(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as folder:
            root = Path(folder)
            entry, rules, dependency, unrelated = [root/name for name in ('main.py', 'rules.md', 'policy.py', '1.py')]
            for path in (entry, rules, dependency, unrelated):
                path.write_bytes(b'')
            modules = {'policy': SimpleNamespace(__file__=str(dependency))}
            expected = source_hashes(root, entry, rules, modules)
            self.assertEqual(set(expected), {str(p) for p in (entry, rules, dependency)})
            unrelated.unlink()
            self.assertEqual(source_hashes(root, entry, rules, modules), expected)
            dependency.write_bytes(b'changed')
            self.assertNotEqual(source_hashes(root, entry, rules, modules), expected)
            dependency.unlink()
            with self.assertRaises(FileNotFoundError):
                source_hashes(root, entry, rules, modules)

    def test_empty_module_inventory_keeps_entrypoint_and_rules(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as folder:
            root = Path(folder)
            entry, rules = root/'main.py', root/'rules.md'
            entry.write_bytes(b'pass')
            rules.write_bytes(b'rules')
            self.assertEqual(len(source_hashes(root, entry, rules, {})), 2)
            synthetic = {'torch.classes': SimpleNamespace(__file__='_classes.py')}
            self.assertEqual(len(source_hashes(root, entry, rules, synthetic)), 2)
            entry.unlink()
            with self.assertRaises(FileNotFoundError):
                source_hashes(root, entry, rules, {})


if __name__ == '__main__':
    unittest.main()
