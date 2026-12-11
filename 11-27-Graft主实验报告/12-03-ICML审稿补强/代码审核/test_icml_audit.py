import unittest

import numpy as np

import audit_icml_r3_offline as audit


class OfflineAuditTest(unittest.TestCase):
    def test_vectorized_certificate_matches_signed_scalar_implementation(self):
        rng = np.random.default_rng(21)
        stream = rng.choice([-1., -.1, 0., .2, 1.], p=[.09, .1, .25, .23, .33], size=(12, 200))
        for delta in (.05, .05 / 3, .05 / 12):
            scalar = [audit.betting_sequential_certify(row, delta=delta)["stop_n"] or 0 for row in stream]
            np.testing.assert_array_equal(audit.stop_times(stream, delta), scalar)

    def test_bootstrap_uses_paired_and_complete_rows(self):
        a, b = np.array([1., np.nan, .5, 0.]), np.array([0., .1, .4, 0.])
        result = audit.statistics(a, b, audit.draws(len(a), 100, 5))
        self.assertEqual(result["paired_n"], 3)
        self.assertAlmostEqual(result["delta"], 1.1 / 3.)
        identical = audit.statistics(a, a, audit.draws(len(a), 100, 5))
        self.assertEqual(identical["p"], 1.)

    def test_symmetric_head_has_exactly_fifteen_features(self):
        row = {"structure": dict.fromkeys(["steps", "length", "worker0", "worker1", "worker2"], 0.)}
        state = {"pre": .5, "glm_pre": .7, "det": {audit.v3.FUSION: .3}, "clusters": [.15] * 6}
        vector = audit.compact15([row], [state], audit.v3.FUSION)[0]
        self.assertEqual(len(vector), 15)
        self.assertFalse(any(key.startswith("peer") for key in vector))


if __name__ == "__main__":
    unittest.main()
