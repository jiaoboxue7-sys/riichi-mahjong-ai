import tempfile
from pathlib import Path
import unittest

import finalize_frozen_pair as recovery


class RecoveryIntegrityTests(unittest.TestCase):
    def test_unchanged_source(self):
        with tempfile.TemporaryDirectory(dir=recovery.ROOT) as folder:
            source = Path(folder) / 'actual.py'
            source.write_bytes(b'pass\n')
            self.assertEqual(recovery.verify_sources({str(source): recovery.sha(source)}, []), [])

    def test_explicit_missing_empty_file_is_recorded(self):
        with tempfile.TemporaryDirectory(dir=recovery.ROOT) as folder:
            missing = Path(folder) / '1.py'
            audit = recovery.verify_sources({str(missing): recovery.EMPTY_SHA256}, [missing])
            self.assertEqual(len(audit), 1)
            with self.assertRaises(RuntimeError):
                recovery.verify_sources({str(missing): recovery.EMPTY_SHA256}, [])

    def test_nonempty_missing_and_modified_sources_cannot_be_exempted(self):
        with tempfile.TemporaryDirectory(dir=recovery.ROOT) as folder:
            source = Path(folder) / 'actual.py'
            source.write_bytes(b'original')
            expected = {str(source): recovery.sha(source)}
            source.write_bytes(b'changed')
            with self.assertRaises(RuntimeError):
                recovery.verify_sources(expected, [source])
            source.unlink()
            with self.assertRaises(RuntimeError):
                recovery.verify_sources(expected, [source])


if __name__ == '__main__':
    unittest.main()
