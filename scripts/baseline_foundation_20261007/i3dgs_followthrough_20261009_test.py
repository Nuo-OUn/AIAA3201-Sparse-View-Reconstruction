"""Fail-closed checkpoint/trace pairing tests using retained real metadata."""
import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import i3dgs_followthrough_20261009 as m


class NativeCheckpointEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.metadata = m.read(m.checkpoint(m.CASES[0], 100) / 'metadata.json')
        self.events = m.read(m.SOURCE / m.CASES[0] / 'events.json')
        self.event = m.event_for_epoch(self.events, 100)
        self.names = [r['info']['name'] for r in self.metadata['keyframes']]

    def check(self):
        return m.inspect_checkpoint(self.metadata, self.event, self.names)

    def test_all_real_metadata_and_trace_match(self):
        for case in m.CASES:
            events = m.read(m.SOURCE / case / 'events.json')
            for epoch in m.EPOCHS:
                md = m.read(m.checkpoint(case, epoch) / 'metadata.json')
                result = m.inspect_checkpoint(md, m.event_for_epoch(events, epoch), [r['info']['name'] for r in md['keyframes']])
                self.assertTrue(all(r['pose_trace_max_abs'] == 0 for r in result))

    def test_wrong_epoch_path_rejected(self):
        self.event['path'] += '/1'
        with self.assertRaises(ValueError):
            m.event_for_epoch(self.events, 100)

    def test_mismatched_pose_rejected(self):
        self.metadata['keyframes'][0]['Rt'][0][3] += .001
        with self.assertRaises(ValueError):
            self.check()

    def test_nan_exposure_rejected(self):
        self.event['keyframes'][0]['colour_corr'][0][0] = float('nan')
        with self.assertRaises(ValueError):
            self.check()

    def test_test_rgb_keyframe_rejected(self):
        self.metadata['keyframes'][0]['info']['is_test'] = True
        with self.assertRaises(ValueError):
            self.check()

    def test_reference_pose_rejected(self):
        self.metadata['keyframes'][0]['info']['gt_Rt'] = copy.deepcopy(self.metadata['keyframes'][0]['Rt'])
        with self.assertRaises(ValueError):
            self.check()

    def test_unknown_name_rejected(self):
        self.metadata['keyframes'][0]['info']['name'] = 'UNKNOWN.png'
        with self.assertRaises(ValueError):
            self.check()

    def test_missing_save_rejected(self):
        self.events.remove(self.event)
        with self.assertRaises(ValueError):
            m.event_for_epoch(self.events, 100)


if __name__ == '__main__':
    unittest.main()
