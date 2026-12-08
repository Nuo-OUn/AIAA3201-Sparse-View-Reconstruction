"""CPU regression of exact fallback import and append-only budget accounting."""
import contextlib
import io
import json
from pathlib import Path
import runpy
import sys
import tarfile
import tempfile
import types
import unittest
from unittest import mock

import co3d_full_assets as assets


class ImportTransfer(unittest.TestCase):
    def exercise(self, names, ledger, expected_error=None):
        with tempfile.TemporaryDirectory(prefix='co3d_import_') as temp:
            root = Path(temp)
            base, raw, cache = root/'runs/check', root/'data/raw/input', root/'data/raw/cache'
            base.mkdir(parents=True)
            before = b'{"reserved_bytes":31}\n'
            (base/'network_reservations.jsonl').write_bytes(before)
            packet = root/'packet.tar'
            with tarfile.open(packet, 'w') as tar:
                for name, payload in [*names, ('runs/check/network_reservations.jsonl', ledger)]:
                    member = tarfile.TarInfo(name)
                    member.size = len(payload)
                    tar.addfile(member, io.BytesIO(payload))
            stub = types.SimpleNamespace(ROOT=root, BASE=base, RAW=raw, CACHE=cache, materialize=assets.materialize)
            target = Path(__file__).with_name('co3d_import_transfer.py')
            with mock.patch.dict(sys.modules, {'co3d_full_assets': stub}), \
                    mock.patch.object(sys, 'argv', [str(target), str(packet)]), contextlib.redirect_stdout(io.StringIO()) as captured:
                if expected_error:
                    with self.assertRaises(expected_error):
                        runpy.run_path(str(target), run_name='__main__')
                    self.assertEqual((base/'network_reservations.jsonl').read_bytes(), before)
                else:
                    runpy.run_path(str(target), run_name='__main__')
                    summary = json.loads(captured.getvalue())
                    self.assertEqual(summary['source_reserved_bytes'], 35)
                    self.assertEqual((base/'network_reservations.jsonl').read_bytes(), ledger)
                    self.assertEqual((raw/'image.jpg').read_bytes(), b'abcd')

    def test_valid_exact_import_and_append(self):
        self.exercise([('data/raw/input/image.jpg', b'abcd')], b'{"reserved_bytes":31}\n{"reserved_bytes":4}\r\n')

    def test_cannot_reset_failed_request_budget(self):
        self.exercise([], b'{"reserved_bytes":4}\n', ValueError)

    def test_cannot_exceed_budget(self):
        self.exercise([], b'{"reserved_bytes":31}\n{"reserved_bytes":4000000000}\n', ValueError)

    def test_traversal_rejected(self):
        self.exercise([('data/raw/input/../../elsewhere', b'abcd')], b'{"reserved_bytes":31}\n', ValueError)

    def test_unrelated_project_path_rejected(self):
        self.exercise([('p4/trainer.py', b'abcd')], b'{"reserved_bytes":31}\n', ValueError)


if __name__ == '__main__':
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ImportTransfer))
    target = assets.ROOT/'runs/baseline_foundation_20261007/co3d_transfer_tests/import_regression.json'
    assets.save(target, {'status': 'PASS' if result.wasSuccessful() else 'FAIL', 'tests': result.testsRun,
        'gpu_seconds': 0, 'network_requests': 0, 'source_sha256': assets.sha(Path(__file__).with_name('co3d_import_transfer.py').read_bytes())})
    raise SystemExit(not result.wasSuccessful())
