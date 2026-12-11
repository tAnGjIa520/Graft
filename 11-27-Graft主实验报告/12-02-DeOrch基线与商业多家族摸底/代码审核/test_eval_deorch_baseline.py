"""Synthetic CPU tests. No historical panel or encoder is opened."""

import hashlib
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import eval_deorch_baseline as deorch


class MatcherTests(unittest.TestCase):
    def test_density_weights_probe_match_and_ts_features(self):
        probes = np.array([[3., 0.], [1., 0.], [0., 2.]])
        outcomes = np.array([[1., 0.], [1., 1.], [0., 1.]])
        matcher = deorch.Matcher(probes, outcomes)
        cross = np.exp(-1. / .02)
        density = np.array([2 + cross, 2 + cross, 1 + 2 * cross])
        rho = 1 / (density / np.median(density) + .01)
        expected_weights = rho * [1., 1., np.exp(-1. / .05)]
        expected_weights /= expected_weights.sum()
        scores, features = matcher.project([[2., 0.]])
        np.testing.assert_allclose(matcher.density, density)
        np.testing.assert_allclose(matcher.rho, rho)
        np.testing.assert_allclose(scores[0], expected_weights @ outcomes)
        np.testing.assert_allclose(features[0], [[sum(rho[:2]) / sum(rho), 0.], [rho[1] / sum(rho), 0.]])
        self.assertEqual(deorch.H_REL, (.02, .05, .10, .20))

    def test_invalid_plan_and_exact_tie_keep_base(self):
        scores = np.array([[.1, .9], [0., .25], [0., .5], [.5, .6]])
        actions = deorch.static_actions(scores, np.array([False, True, True, True]), .25)
        np.testing.assert_array_equal(actions, [0, 0, 1, 0])

    def test_validation_tuning_only_reads_chosen_validation_rewards(self):
        scores = dict.fromkeys(deorch.H_REL, np.array([[.8, .1], [.8, .1]]))
        scores[.10] = np.array([[.1, .8], [.8, .1]])
        val = [(0, 1), (1, 0)]
        allowed = np.array([True, False])
        self.assertEqual(deorch.tune(val, scores, allowed, 0., lambda row, arm: row[arm]), .10)
        self.assertEqual(deorch.tune(val, scores, allowed, 1., lambda row, arm: row[arm]), .05)

    def test_bad_probes_and_nonfinite_embeddings_fail_closed(self):
        for embeddings, labels in (([[0., 0.]], [[0, 1]]), ([[float("nan"), 1.]], [[0, 1]]),
                                   ([[1., 0.]], [[0, 2]])):
            with self.subTest(embeddings=embeddings, labels=labels), self.assertRaises(ValueError):
                deorch.Matcher(embeddings, labels)


class PosteriorTests(unittest.TestCase):
    def test_rank_one_equals_precision_matrix_formula(self):
        x = np.array([[.1, 1., -.2], [.3, .8, .25], [1.3, -.5, -.1]])
        residuals = np.array([.8, -.2, .1])
        posterior = deorch.Posterior(3)
        for features, value in zip(x, residuals, strict=True):
            posterior.update(features, value)
        correct_covariance = np.linalg.inv(np.eye(3) + x.T @ x / .01)
        np.testing.assert_allclose(posterior.covariance, correct_covariance, atol=1e-13)
        np.testing.assert_allclose(posterior.mean, correct_covariance @ x.T @ residuals / .01, atol=1e-13)
        np.testing.assert_allclose(posterior.corrections(x[:2], None), x[:2] @ posterior.mean)

    def test_shared_projection_uses_joint_thompson_draw(self):
        posterior = deorch.Posterior(2)
        rng = np.random.default_rng(22)
        features = np.array([[.3, .4], [.6, .8]])
        for _ in range(10):
            draw = posterior.corrections(features, rng)
            self.assertAlmostEqual(draw[1], 2 * draw[0])

    def test_only_chosen_arm_is_revealed_and_freeze_preserves_posterior(self):
        scores = np.array([[.49, .50], [.49, .50], [.49, .50]])
        phi = np.array([[[1.], [1.]], [[.5], [1.]], [[0.], [2.]]])
        eligible = [True, True, False]
        archive = {(0, 1): 0, (1, 0): 1, (2, 0): 1}
        seen = []
        def reveal(index, arm):
            seen.append((index, arm))
            return archive[index, arm]

        posterior = deorch.Posterior(1)
        np.testing.assert_array_equal(deorch.route_stream(scores, phi, eligible, 0., posterior, None, reveal), [1, 0, 0])
        self.assertEqual(seen, [(0, 1), (1, 0), (2, 0)])
        mean, cov = posterior.mean.copy(), posterior.covariance.copy()
        deorch.route_stream(scores, phi, eligible, 0., posterior, np.random.default_rng(19))
        np.testing.assert_array_equal(posterior.mean, mean)
        np.testing.assert_array_equal(posterior.covariance, cov)

    def test_five_draws_reproducible_and_frozen_test_ignores_reward(self):
        def row():
            return {"arms": {"Base": {"state": "complete", "correct": 1},
                             "last-API": {"state": "complete", "correct": 0}}}
        val, test = [row()], [row() for _ in range(3)]
        pack = (np.tile([.49, .50], (3, 1)), np.tile([[[.3], [.5]]], (3, 1, 1)), np.ones(3, dtype=bool))
        val_pack = tuple(item[:1] for item in pack)
        first = dict(deorch.online_actions(11, "ts", 5, .2, val, test, val_pack, pack))
        for item in test:
            item["arms"]["Base"]["correct"] = 0
            item["arms"]["last-API"]["correct"] = 1
        changed = dict(deorch.online_actions(11, "ts", 5, .2, val, test, val_pack, pack))
        self.assertEqual(len(first), 10)
        for tag in first:
            if "Frozen" in tag:
                np.testing.assert_array_equal(first[tag], changed[tag])


class ReplayTests(unittest.TestCase):
    def test_full_synthetic_seed_replays_references_and_writes_paired_scopes(self):
        import eval_graft_v3_iid as v3

        def panel(n, prefix):
            rows = []
            for i in range(n):
                valid = i != 0
                rows.append({"id": f"{prefix}-{i}", "domain": v3.DOMAINS[i % len(v3.DOMAINS)],
                             "arms": {"Base": {"state": "complete" if valid else "invalid_plan",
                                               "correct": i % 2, "calls": [1, 2] if valid else []},
                                      "last-API": {"state": "complete" if valid else "cache_missing",
                                                   "correct": (i + 1) % 2 if valid else None, "calls": [1, 3]},
                                      "all-API": {"state": "complete", "correct": (i + 1) % 2, "calls": [3, 3]},
                                      "Single-API": {"state": "complete" if i % 3 else "cache_missing",
                                                     "correct": (i + 1) % 2, "calls": [3]}}})
            return tuple(rows)

        p = SimpleNamespace(train=panel(400, "train"), val=panel(200, "val"), test=panel(385, "test"))
        rng = np.random.default_rng(19)
        vectors = {r["id"]: rng.standard_normal(4) for r in (*p.train, *p.val, *p.test)}
        u = v3.Utility(5, 0., lam=.01)
        values = {name: [v3.fixed_row(r, u, name) for r in p.test] for name in deorch.FIXED}
        values.update({name: [v3.keep(r, u) for r in p.test] for name in deorch.GRAFT})
        sizes = {"overall": list(range(len(p.test))),
                 **{d: [i for i, r in enumerate(p.test) if r["domain"] == d] for d in v3.DOMAINS},
                 "Single-GLM-matched": [i for i, value in enumerate(values["Single-GLM-low"]) if value is not None]}
        point = {"scheme": "lagrangian", "kappa": 5, "lambda": .01, "c_verify": 0., "cost_label": "0.0",
                 "validation_locks": {name: {"theta": None, "window": None} for name in deorch.GRAFT},
                 "results": {scope: {name: v3.summarize(v3.pick(out, idx), u) for name, out in values.items()}
                             for scope, idx in sizes.items()},
                 "paired": {name: {ref: v3.paired_stats(values[name], values[ref], u) for ref in deorch.FIXED[:3]}
                            for name in deorch.GRAFT}}
        point = json.loads(json.dumps(point))
        frozen = {"seed": 11, "points": [point],
                  "partition_ids_sha": {name: v3.digest(v3.canonical([r["id"] for r in rows]))
                                        for name, rows in vars(p).items()}}
        with (patch.multiple(v3, KAPPAS=(5,), LAMBDAS=(.01,), VERIFY_COSTS=(0.,)),
              patch.object(v3, "train_models", return_value={}), patch.object(v3, "frozen_prediction", return_value=())):
            run = deorch.evaluate_seed(v3, 11, p, frozen, {}, vectors, {}, "mean", 1)
            self.assertEqual(run["forced_base"], {"train": 1, "val": 1, "test": 1})
            arm = "DeOrch-Online-Mean"
            self.assertEqual(run["points"][0]["paired"][arm]["Base"]["n"], 385)
            self.assertEqual(run["points"][0]["paired"][arm]["Single-GLM-low"]["n"], 256)
            self.assertEqual(run["points"][0]["paired_single_matched"][arm]["Base"]["n"], 256)
            self.assertEqual(len(run["points"][0]["ordered_action_sha256"][arm]), hashlib.sha256().digest_size * 2)
            aggregate = deorch.aggregate(v3, [run])
            self.assertIn("k5/0.0", aggregate["frontiers"])
            point["paired"][deorch.GRAFT[0]]["Base"]["mean_delta"] = .5
            with self.assertRaisesRegex(ValueError, "Historical Graft pair mismatch"):
                deorch.evaluate_seed(v3, 11, p, frozen, {}, vectors, {}, "mean", 1)


if __name__ == "__main__":
    unittest.main()
