import unittest
import numpy as np
from p4.verify_reference import fundamental, sampson, summarize_verification


class ReferenceVerificationTests(unittest.TestCase):
    def test_direction_decision_requires_finite_sufficient_geometric_evidence(self):
        import copy
        pair = {'matches': 25, 'scores': {
            'c2w': {'median_sampson_px': .2, 'positive_depth_fraction': .95},
            'w2c': {'median_sampson_px': 4., 'positive_depth_fraction': .3}}}
        evidence = [copy.deepcopy(pair) for _ in range(6)]
        self.assertEqual(summarize_verification(evidence)[1], 'c2w')
        self.assertIsNone(summarize_verification(evidence[:5])[1])
        self.assertIsNone(summarize_verification([])[1])
        for scores in ({'median_sampson_px': float('nan')},
                       {'median_sampson_px': -1.}, {'positive_depth_fraction': 1.1}):
            changed = copy.deepcopy(evidence)
            changed[0]['scores']['c2w'].update(scores)
            with self.assertRaisesRegex(ValueError, 'geometric scores'):
                summarize_verification(changed)
        for row in evidence:
            row['scores']['c2w']['positive_depth_fraction'] = .8
        self.assertIsNone(summarize_verification(evidence)[1])

    def test_known_two_view_epipolar_geometry_and_wrong_direction(self):
        angle = .22
        c1 = np.eye(4)
        c2 = np.eye(4)
        c2[:3, :3] = [[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]]
        c2[:3, 3] = [.4, .15, .1]
        k = np.array([[260., 0, 120], [0, 250, 130], [0, 0, 1]])
        points = np.random.default_rng(2026).uniform([-1, -.7, 3], [1, .7, 6], (100, 3))
        def project(c):
            x = np.c_[points, np.ones(len(points))] @ np.linalg.inv(c)[:3].T @ k.T
            return x[:, :2] / x[:, 2:]
        a, b = project(c1), project(c2)
        self.assertLess(float(sampson(fundamental(c1, c2, k, k), a, b).max()), 1e-10)
        self.assertGreater(float(np.median(sampson(fundamental(np.linalg.inv(c1), np.linalg.inv(c2), k, k), a, b))), 2.)


if __name__ == '__main__':
    unittest.main()
