import unittest
import numpy as np

from betting import lower_bound, replay
from probe import dag, final_tag, time_equal
from stress import sample, tilted_support
from routing_core import STRUCTURE, Ridge, TokenLength, choose_action, choose_peers, evoi_target
from rlpr_formats import typed_match


class BettingTests(unittest.TestCase):
    def test_invariants(self):
        with self.assertRaises(AssertionError):
            replay([[-.000302]], [[False]], -1.1, 1.)
        with self.assertRaises(AssertionError):
            replay([[1.01]], [[True]], -1.1, 1.)
        self.assertEqual(replay([[-.000302]], [[True]], -1.1, 1.)["stop"][0], 0)
        self.assertEqual(replay([[0.]*100], [[False]*100], -1.1, 1.)["log_wealth"][0], 0)

    def test_filter_and_calendar_index(self):
        for method in ("dc-eb", "dc-ons"):
            result = replay([[1.]*50], [[True]*50], -1.1, 1., method=method)
            padded = replay([[0., 1.]*50], [[False, True]*50], -1.1, 1., method=method)
            self.assertEqual(padded["stop"][0], 2*result["stop"][0])
            np.testing.assert_allclose(padded["log_wealth"], result["log_wealth"])

    def test_all_ons_and_filtered_ons_are_calendar_equivalent(self):
        d, e = sample(np.random.default_rng(23), (20, 100), .02, "skew")
        for cap in (.5, .75):
            filtered = replay(d, e, -1.27, 1., method="dc-ons", cap=cap)
            complete = replay(d, e, -1.27, 1., method="all-ons", cap=cap)
            for key in filtered:
                np.testing.assert_array_equal(filtered[key], complete[key])

    def test_predictability_and_nested_inversion(self):
        d = np.array([[1.]*49 + [-1.1]])
        e = d != 0
        self.assertEqual(replay([[1.]], [[True]], -1.1, 1.)["log_wealth"][0], 0)
        for cap in (.5, .75):
            for method in ("orig", "dc-eb", "dc-ons", "all-ons"):
                peaks = [replay(d, e, -1.1, 1., method=method, cap=cap, null=m,
                                freeze_ons_at_zero=True)["log_peak"][0] for m in np.linspace(-1., .99, 33)]
                self.assertTrue(np.all(np.diff(peaks) <= 1e-13))
                bound = lower_bound(d, e, -1.1, 1., method=method, cap=cap)[0]
                self.assertGreater(bound, 0.)
                self.assertGreater(replay(d, e, -1.1, 1., method=method, cap=cap, null=bound-.00001,
                                          freeze_ons_at_zero=True)["stop"][0], 0)

    def test_stress_range(self):
        d, e = sample(np.random.default_rng(19), (10, 100), -.001, "skew")
        self.assertTrue(np.all(d[~e] == 0))
        self.assertTrue(np.all((-1.27 <= d) & (d <= 1.)))

    def test_tilt(self):
        values = np.array([-1.04, -.003, 0., .96])
        p = tilted_support(values, .02)
        self.assertAlmostEqual(float(p.sum()), 1.)
        self.assertAlmostEqual(float(values @ p), .02)
        self.assertTrue(np.all(p > 0))


class ProbeTests(unittest.TestCase):
    def test_final_tags(self):
        self.assertEqual(final_tag("<think><answer>bad</answer></think><answer>1.11 s</answer>"), "1.11 s")
        self.assertIsNone(final_tag("<answer>broken"))

    def test_months_years(self):
        self.assertTrue(time_equal("4.65 years", "55.809 months"))
        self.assertFalse(time_equal("4.66 years", "55.809 months"))
        self.assertFalse(time_equal("4.66 months", "55.809 months"))
        self.assertFalse(time_equal("4.66", "55.809 months"))

    def test_dag(self):
        self.assertEqual(dag("access_list = [[], [], [0], 'all']"), [[], [], [0], [0, 1, 2]])

    def test_anchored_typed_grading(self):
        self.assertTrue(typed_match(r"<answer>1.11 \, \text{seconds}</answer>", "1.11 s", "time"))
        self.assertTrue(typed_match(r"<answer>$1.10 \times 10^{18}$ photons</answer>", "1.1e18", "count"))
        self.assertTrue(typed_match("<answer>75,000 units</answer>", "75,000", "count"))
        self.assertTrue(typed_match("<answer>60 months</answer>", "5 years", "time"))
        self.assertFalse(typed_match("<answer>5 months</answer>", "5 years", "time"))
        self.assertFalse(typed_match("<answer>75,000 kg</answer>", "75,000", "count"))
        self.assertFalse(typed_match("It could be 75,000 units.", "75,000", "count"))


class RoutingTests(unittest.TestCase):
    def test_signed_evoi_and_sunk_cost(self):
        np.testing.assert_allclose(evoi_target([[.1, .2], [-.2, -.3]], [[.1, .05], [.2, -.4]]), [-.1, .2])
        self.assertEqual(choose_action(("e",), [.2], [.15], .001, .1, .03, 0., "hybrid", 1),
                         ("bypass", "e", 0))
        self.assertEqual(choose_action(("e",), [.2], [.15], .1, .1, .03, 0., "hybrid", 1),
                         ("cascade", "e", 1))
        self.assertEqual(choose_action(("e",), [0.], [-.1], .1, .1, .03, 0., "hybrid", 1),
                         ("keep", "", 1))

    def test_role_and_ridge(self):
        p = {0:[0., 0., 0., 0., 0., 1.], 1:[0., 1., 0., 1., 0., 0.], 2:[1., 0., 0., 1., 0., 0.]}
        choices, _ = choose_peers([0,0,1,1,2,2], [0,1,0,1,0,1], [.5]*6, p, p)
        self.assertEqual(choices, {0: 1, 1: 2, 2: 0})
        x = np.arange(10.)[:, None]
        fit = Ridge.fit(x, 2*x[:, 0]+3, alpha=.01)
        np.testing.assert_allclose(fit.predict(x), 2*x[:, 0]+3, atol=.01)

    def test_length_fold_excludes_holdout_targets(self):
        rng = np.random.default_rng(7)
        n = 50
        items = [{"pre": dict(zip(STRUCTURE, rng.normal(size=6), strict=True)),
                  "embedding": rng.normal(size=12)} for _ in range(n)]
        folds = np.arange(n) % 5
        y = 5 + rng.lognormal(size=n)
        first = TokenLength(items, y, folds)
        second = TokenLength(items, np.where(folds == 0, y*100, y), folds)
        np.testing.assert_allclose(first.oof[folds == 0], second.oof[folds == 0])
        self.assertEqual(first.head.coef.shape, (9,))
        self.assertTrue((first.predict(items) > 0).all())


if __name__ == "__main__":
    unittest.main()
