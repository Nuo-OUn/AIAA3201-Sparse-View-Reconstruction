"""Boundary checks for the full-output audit, without HPC or model dependencies."""
from pathlib import Path
import tempfile
import unittest
from geoquery_full_output_audit_20261009 import exact_members, finite_series


class AuditBoundaryTests(unittest.TestCase):
    def test_missing_or_extra_frame_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            (path / '0000.png').write_bytes(b'fixture')
            exact_members(path, {'0000.png'})
            with self.assertRaises(ValueError): exact_members(path, {'0000.png', '0001.png'})
            with self.assertRaises(ValueError): exact_members(path, set())

    def test_complete_steps_accepted(self):
        finite_series([{'step': 0, 'value': 1.0}, {'step': 100, 'value': 0.4}], range(0, 200, 100), 'loss')

    def test_missing_duplicate_or_reordered_step_rejected(self):
        for steps in ([0], [0, 0], [100, 0]):
            with self.assertRaises(ValueError):
                finite_series([{'step': step, 'value': 0.5} for step in steps], [0, 100], 'loss')

    def test_nonfinite_value_rejected(self):
        for value in (float('nan'), float('inf'), -float('inf')):
            with self.assertRaises(ValueError): finite_series([{'step': 0, 'value': value}], [0], 'loss')


if __name__ == '__main__':
    unittest.main()
