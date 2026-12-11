import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import expit

import cascade as v2
from hybrid import (FALLBACK, POINTS, PreDecision, RuntimeDecision, cutoff, embed, expected, fit_cv,
                    fit_models, fit_pca, inner_predictions, logits, pre_action, pre_features, realized,
                    restore_tables, run_arm, runtime_action, simulated_actions, split_folds, stack_features)
from run_v21 import fit, require_disjoint


def cdf():
    return restore_tables({
        "0": {"delta_plain": [-3., -2.], "delta_ver": [-4., -3.], "can_verify": [False, True]},
        "1": {"delta_plain": [2., 3.], "delta_ver": [3., 4.], "can_verify": [True, False]},
    })


def base_row(step=1, base=0, last=1):
    return dict(id="a", domain="taco", question="question", probs=[-.2] * step, arms={
        "Base": dict(state="complete", route=[2] * step, calls=[2] * step, correct=base),
        "last-API": dict(state="complete", route=[2] * (step - 1) + [3],
                         calls=[2] * (step - 1) + [3], correct=last)})


class Tests(unittest.TestCase):
    def test_network_socket_is_blocked(self):
        command = """import socket
from run_v21 import disable_network
disable_network()
for family in (socket.AF_INET,socket.AF_INET6):
 try: socket.socket(family)
 except PermissionError: continue
 raise SystemExit(1)
"""
        subprocess.run([sys.executable, "-c", command], check=True, timeout=10)

    def test_pca_train_only_and_is_unchanged_by_projection(self):
        train = [dict(id=str(i), question=f"train {i}") for i in range(400)]
        calls = []
        def encoder(texts):
            calls.extend(texts)
            return np.asarray([[np.cos(int(text.split()[-1]) * (k + .5)) for k in range(10)]
                               for text in texts])
        vectors = embed(train, encoder)
        state = fit_pca(train, vectors, split="graft_train")
        self.assertEqual(calls, [r["question"] for r in train])
        self.assertEqual(np.asarray(state["components"]).shape, (8, 10))
        with self.assertRaises(ValueError):
            fit_pca(train, vectors, split="graft_val")
        with self.assertRaises(ValueError):
            fit_pca(train[:-1], vectors[:-1], split="graft_train")
        np.testing.assert_allclose(np.asarray(state["components"]) @ np.asarray(state["components"]).T,
                                   np.eye(8), atol=1e-12)

    def test_pre_features_exclude_domain_correctness_and_runtime(self):
        row = base_row(2)
        first = pre_features(row, np.zeros(8))
        row.update(domain="musique")
        row["arms"]["Base"].update(correct=1, answers=["known after execution"])
        self.assertEqual(first, pre_features(row, np.zeros(8)))
        with self.assertRaises(ValueError):
            require_disjoint([row], [dict(id="other", question=" question ")])

    def test_fit_entry_never_requests_blind_split(self):
        seen = []
        def source_only(_, name, count):
            seen.append(name)
            return [], {}, None
        sentinel = RuntimeError("stop before model fit")
        with patch("run_v21.signed_split", side_effect=source_only), patch(
                "run_v21.require_disjoint", side_effect=sentinel), patch(
                "pathlib.Path.exists", return_value=False):
            from pathlib import Path
            with self.assertRaisesRegex(RuntimeError, "stop before model fit"):
                fit(Path("source"), Path("dest"))
        self.assertEqual(seen, ["graft_train", "graft_val"])

    def test_cv_uses_shrunk_prior_when_positive_support_is_sparse(self):
        records = [{"x": float(i)} for i in range(12)]
        model, oof = fit_cv(records, [1] + [0] * 11, [.1, 1.])
        self.assertAlmostEqual(model["prior"], 2 / 14)
        self.assertGreater(np.unique(oof).size, 1)
        self.assertLess(oof[0], oof[-1])
        self.assertEqual(model["n"], 12)
        self.assertEqual(model["positives"], 1)

    def test_low_local_probability_prefers_bypass(self):
        action = pre_action(PreDecision(.01, .9, .2, 1), cdf(), False, .15, 5, .005)
        self.assertEqual(action, "BYPASS")

    def test_low_rescue_prefers_keep(self):
        action = pre_action(PreDecision(.8, .02, .6, 2), cdf(), False, .15, 5, .04)
        self.assertEqual(action, "KEEP")

    def test_informative_execution_prefers_cascade(self):
        pre = PreDecision(.55, .7, .55, 2)
        self.assertEqual(pre_action(pre, cdf(), False, .15, 5, .025), "CASCADE")
        self.assertEqual(pre_action(pre, cdf(), True, .15, 5, FALLBACK), "KEEP")

    def test_cost_uses_realized_actions_and_selective_check(self):
        row = base_row(3)
        self.assertEqual(realized(row, "KEEP", 0, 0, 5)["cost"], 3)
        self.assertEqual(realized(row, "BYPASS", 0, 0, 5)["cost"], 7)
        self.assertEqual(realized(row, "CASCADE", 0, 1, 5)["cost"], 8)
        self.assertEqual(realized(row, "CASCADE", 1, 1, 5)["cost"], 9)
        self.assertEqual(realized(row, "CASCADE", 1, 0, 5)["cost"], 4)
        self.assertEqual(realized(row, "BYPASS", 0, 0, 5)["correct"], 1)
        inconsistent = base_row(3)
        inconsistent["arms"]["last-API"]["calls"] = [3]
        with self.assertRaisesRegex(ValueError, "cached Last-API route"):
            realized(inconsistent, "BYPASS", 0, 0, 5)
        pre = PreDecision(.55, .7, .55, 2)
        self.assertEqual(runtime_action(pre, RuntimeDecision(.81, .05, True), True, .15, 5, .02), (0, 0))
        self.assertEqual(runtime_action(pre, RuntimeDecision(.45, .05, True), True, .15, 5, .02), (1, 1))
        self.assertEqual(runtime_action(pre, RuntimeDecision(.45, .05, False), True, .15, 5, .02)[0], 0)

    def test_cutoff_matches_direct_gain_and_cost_saturation(self):
        pre = PreDecision(.55, .7, .55, 97)
        for alpha, kappa in POINTS:
            for theta in (0., .02, .1):
                for check in (0, 1):
                    for p in (.15, .35, .80):
                        direct = v2.decision_gain(p, pre.rescue, pre.harm, pre.steps, check, alpha, kappa)
                        self.assertEqual(p <= cutoff(pre, check, alpha, kappa, theta), direct >= theta)

    def test_selective_voi_matches_enumerated_scenarios_and_charges_theta_once(self):
        pre = PreDecision(.54, .7, .55, 3)
        values = [(0, False, -3., -4.), (0, True, -2., -3.),
                  (1, True, 2., 3.), (1, False, 3., 4.)]
        alpha, kappa, theta = .15, 5, .04
        result = 0.
        escalation_rate = 0.
        gross = 0.
        for local, can_verify, plain_shift, verify_shift in values:
            plain = expit(logits(pre.p_local) + plain_shift)
            check = can_verify and .20 <= plain <= .80
            score = expit(logits(pre.p_local) + verify_shift) if check else plain
            switch = v2.decision_gain(score, pre.rescue, pre.harm, pre.steps, check, alpha, kappa) >= theta
            reward = (1. - pre.harm if local else pre.rescue) if switch else local
            mass = (pre.p_local if local else 1 - pre.p_local) / 2
            scenario = mass * v2.utility(reward, pre.steps + check + kappa * switch, alpha, kappa)
            gross += scenario
            result += scenario - mass * theta * switch
            escalation_rate += mass * switch
        _, bypass, cascade = expected(pre, cdf(), True, alpha, kappa, theta)
        p_bypass = pre.p_local * (1 - pre.harm) + (1 - pre.p_local) * pre.rescue
        self.assertAlmostEqual(bypass, v2.utility(p_bypass, 7, alpha, kappa) - theta)
        self.assertAlmostEqual(cascade, result)
        self.assertAlmostEqual(cascade, gross - theta * escalation_rate)
        with patch("hybrid.expected", return_value=(.5, .49, .51)):
            self.assertEqual(pre_action(pre, cdf(), True, alpha, kappa, theta), "CASCADE")

    def test_verification_probability_depends_on_pre_score(self):
        scenarios = cdf()["0"]
        low, middle, high = [PreDecision(p, .7, .55, 1) for p in (1e-8, .85, 1 - 1e-8)]
        flags = [simulated_actions(scenarios, r, True, .15, 5, .01)[0] for r in (low, middle, high)]
        self.assertEqual([check.sum() for check in flags], [0, 1, 0])

    def test_nested_features_ignore_outer_holdout_labels(self):
        y = np.array([0, 1] * 25)
        folds = split_folds(y)
        features = [dict(x=float(i % 7), a=float(i % 3)) for i in range(50)]
        original = inner_predictions(features, y, folds, 2)
        changed = y.copy()
        changed[folds == 2] ^= 1
        np.testing.assert_array_equal(original, inner_predictions(features, changed, folds, 2))
        self.assertEqual(set(stack_features(original, original)[0]), {"logit_pre", "logit_exec"})

    def test_models_store_separate_bases_stacks_and_shared_subgroup_folds(self):
        n = 80
        rows = [dict(base_row(base=i % 2, last=int(i % 5 < 3)), id=str(i)) for i in range(n)]
        keys = ["pre", "exec_plain", "exec_ver"]
        features = {key: {} for key in keys}
        for i, row in enumerate(rows):
            tid = row["id"]
            features["pre"][tid] = dict(multistep=int(i % 3 == 0), worker0=int(i % 4 == 0),
                                       worker1=int(i % 4 == 1), worker2=int(i % 4 > 1), pca_0=i % 5)
            features["exec_plain"][tid] = dict(exec_signal=i % 7)
            features["exec_ver"][tid] = dict(verdict=i % 3, verifier_available=1)
        models, table, oof = fit_models(rows, features)
        self.assertEqual(set(models), set(keys + ["plain_stack", "ver_stack", "rescue", "harm"]))
        self.assertEqual(set(models["exec_plain"]["model"]["names"]), {"exec_signal"})
        for kind in ("plain_stack", "ver_stack"):
            self.assertEqual(set(models[kind]["model"]["names"]), {"logit_pre", "logit_exec"})
        for model in models.values():
            self.assertIsNotNone(model["oof_brier"])
        self.assertEqual(len(table["0"]["delta_plain"]), 40)
        folds = split_folds(np.array([i % 2 for i in range(n)]))
        self.assertEqual([r["fold"] for r in oof], folds.tolist())
        self.assertTrue(all(r["q_harm"] is None if r["local_correct"] == 0 else r["q_rescue"] is None
                            for r in oof))

    def test_v2_replay_agrees_with_original_executor(self):
        for steps in (1, 2, 5):
            row = base_row(steps)
            pre = {"a": PreDecision(.65, .9, .65, steps)}
            legacy = {"a": .28}
            rates = {"global_rates": [.4, .12], "groups": {}}
            for theta in (.01, .10, FALLBACK):
                setup = v2.design(row, v2.TIERS[1], legacy, legacy, rates, .15, 5, {})
                old = v2.execute(row, setup, theta, 5)
                reproduced = run_arm(row, "v2.0", .15, 5, theta, pre, {}, cdf(), legacy, rates)
                self.assertEqual(old, {x: reproduced[x] for x in old})


if __name__ == "__main__":
    unittest.main()
