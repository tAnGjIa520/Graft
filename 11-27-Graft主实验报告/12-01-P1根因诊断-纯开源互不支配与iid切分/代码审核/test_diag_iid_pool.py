import builtins
from collections import Counter
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import diag_iid_pool as diag


def reply(correct):
    return {"correct": int(correct), "usage": {"completion_tokens": 20}}


def row(domain, i, *, complete=True, glm=True):
    tid = f"{domain}-{i}"
    base = {"state": "complete" if complete else "invalid",
            "correct": int(complete and i % 2 == 0), "route": [i % 3],
            "calls": [i % 3] if complete else [], "answers": [reply(i % 2 == 0)] if complete else []}
    return {"id": tid, "domain": domain, "question": f"Example {tid}", "probs": [-.5],
            "original_split": "fixture",
            "arms": {"Base": base, "last-API": {**base}},
            "specialists": {str(role): {
                "single": reply((i + role) % 4 < 2) if role != 3 or glm else None,
                "last": reply((3 * i + role) % 5 < 3) if complete else None,
            } for role in (3, 4, 5, 6)}}


def fake_panel():
    return [row(domain, i, complete=i != 0, glm=i % 5 != 0)
            for domain, n in diag.DOMAIN_TEST.items() for i in range(150 + n)]


def action_inputs(r):
    tables = {str(label): {"delta_plain": np.zeros(4), "delta_ver": np.zeros(4),
                           "can_verify": np.zeros(4, dtype=bool)} for label in (0, 1)}
    predicted = {r["id"]: {"p0": .25, "steps": 1, "plain": .2, "legacy": .95,
                           "experts": {4: {"rescue": .9, "harm": .05, "bucket": [.05, .8]},
                                       5: {"rescue": .01, "harm": .95, "bucket": [.01, .95]}}}}
    return tables, predicted


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.rows = fake_panel()

    def test_every_seed_has_exact_domain_sizes_and_no_overlap(self):
        plans = set()
        for seed in diag.SEEDS:
            for point in diag.points():
                if point.name.startswith("A"):
                    self.assertNotIn(3, point.costs)
                else:
                    self.assertEqual(set(point.costs), {3, 4, 5})
            split = diag.stratify(self.rows, seed)
            self.assertEqual(len(split.train), 400)
            self.assertEqual(len(split.val), 200)
            self.assertEqual(len(split.test), 385)
            self.assertEqual(Counter(r["domain"] for r in split.train), dict.fromkeys(diag.DOMAIN_TEST, 100))
            self.assertEqual(Counter(r["domain"] for r in split.val), dict.fromkeys(diag.DOMAIN_TEST, 50))
            self.assertEqual(Counter(r["domain"] for r in split.test), diag.DOMAIN_TEST)
            ids = {r["id"] for r in split.train + split.val + split.test}
            questions = {diag.question_key(r) for r in split.train + split.val + split.test}
            self.assertEqual(len(ids), 985)
            self.assertEqual(len(questions), 985)
            plans.add(frozenset(r["id"] for r in split.test))
            self.assertEqual(split, diag.stratify(list(reversed(self.rows)), seed))
        self.assertEqual(len(plans), 5)
        self.assertEqual(len({p.name for p in diag.points()}), 20)

    def test_duplicate_id_and_normalized_question_fail_closed(self):
        left, right = self.rows[:2]
        with self.assertRaisesRegex(ValueError, "Duplicate ID"):
            diag.require_unique_questions([left, {**right, "id": left["id"]}])
        with self.assertRaisesRegex(ValueError, "Duplicate normalized question"):
            diag.require_unique_questions([left, {**right, "question": left["question"].replace(" ", "　")}])

    def test_each_expert_cache_must_match_a_known_hash(self):
        with patch.object(diag, "assemble", return_value=(self.rows[:400], {}, None, {}, {})):
            with self.assertRaisesRegex(ValueError, "Specialist cache SHA-256 mismatch"):
                diag.load_panel(Path("/legacy"), Path("/specialists"))


class TrainingTests(unittest.TestCase):
    def test_fresh_fit_no_historical_weight_reads_and_train_only_telemetry(self):
        split = diag.stratify(fake_panel(), diag.SEEDS[0])
        rng = np.random.default_rng(702)
        vectors = rng.normal(size=(400, 10))
        telemetry = {
            tier: {r["id"]: {"signal": float(rng.normal()), "verifier_available": 1}
                   for r in split.train + split.val + split.test if diag.cascade.eligible(r)}
            for tier in diag.cascade.TIERS[:3]
        }
        allowed = {r["id"] for r in split.train if diag.cascade.eligible(r)}
        fit_detector, fit_router = diag.cascade.fit_cv, diag.p1.fit_models
        native_open, path_open = builtins.open, Path.open

        def prohibit(path):
            if isinstance(path, (str, Path)) and "lock.json" in str(path):
                self.fail(f"Resplit training attempted to read historical weights {path}")

        def guarded_open(path, *args, **kwargs):
            prohibit(path)
            return native_open(path, *args, **kwargs)

        def guarded_path(path, *args, **kwargs):
            prohibit(path)
            return path_open(path, *args, **kwargs)

        with patch("builtins.open", new=guarded_open), patch.object(Path, "open", guarded_path), \
                patch.object(diag.cascade, "fit_cv", wraps=fit_detector) as detector, \
                patch.object(diag.p1, "fit_models", wraps=fit_router) as router, \
                patch.object(diag.hybrid, "fit_pca", wraps=diag.hybrid.fit_pca) as pca8, \
                patch.object(diag.p1, "fit_representation", wraps=diag.p1.fit_representation) as pca4:
            fit = diag.fit_seed_models(split.train, vectors, telemetry)
            self.assertEqual(detector.call_count, 2)
            self.assertEqual(router.call_count, 1)
            self.assertEqual(set(router.call_args.args[1]), allowed)
            for tier_rows in router.call_args.args[2].values():
                self.assertEqual(set(tier_rows), allowed)
            self.assertIs(pca4.call_args.args[0], split.train)
            self.assertIs(pca8.call_args.args[0], split.train)
            self.assertEqual(set(fit["legacy_models"]), set(diag.cascade.TIERS[1:3]))
            self.assertEqual(np.asarray(fit["legacy_pca"]["components"]).shape, (8, 10))
            self.assertEqual(np.asarray(fit["representation"]["pca"]).shape, (4, 10))
            self.assertEqual(np.asarray(fit["representation"]["centers"]).shape, (6, 10))
            self.assertEqual(set(fit["model"]["execution"]), {"plain", "verifier"})
            self.assertEqual(set(fit["model"]["experts"]), {"3", "4", "5", "6"})
            predicted = diag.predict_seed(split.val[:4], rng.normal(size=(4, 10)), telemetry, fit)
            self.assertEqual(set(predicted), set(diag.POLICIES))
            self.assertEqual(set(predicted[diag.LEGACY]), {r["id"] for r in split.val[:4]})

    def test_pipeline_fits_and_locks_before_seeing_test_predictions(self):
        rows = fake_panel()
        vectors = {r["id"]: np.zeros(10) for r in rows}
        split = diag.stratify(rows, diag.SEEDS[0])
        events = []

        def fit(actual, *_):
            self.assertEqual(actual, split.train)
            events.append("fit")
            return {"model": {"tables": {}}}

        def predict(actual, *_):
            events.append({split.val[0]["id"]: "val", split.test[0]["id"]: "test"}[actual[0]["id"]])
            return {}

        def lock(actual, *_):
            self.assertEqual(actual, split.val)
            events.append("lock")
            return {}

        def score(actual, *_):
            self.assertEqual(actual, split.test)
            events.append("score")
            return {}

        point = diag.points()[0]
        with patch.object(diag, "fit_seed_models", side_effect=fit), \
                patch.object(diag, "predict_seed", side_effect=predict), \
                patch.object(diag, "control_lock", side_effect=lock), \
                patch.object(diag, "select_policy", side_effect=lock), \
                patch.object(diag, "evaluate_point", side_effect=score), \
                patch.object(diag, "points", return_value=[point]):
            diag.run_seed(diag.SEEDS[0], rows, vectors, {})
        self.assertEqual(events, ["fit", "val", *(["lock"] * (1 + len(diag.POLICIES))), "test", "score"])


class PolicyTests(unittest.TestCase):
    def test_two_by_two_and_static_paths_use_expected_actions_and_common_detector(self):
        r = row("dapo", 12)
        point = diag.p1.Point("test", .15, {4: 3, 5: 8})
        tables, direct = action_inputs(r)
        bucket = {r["id"]: {**direct[r["id"]], "experts": {
            role: {**spec, "rescue": spec["bucket"][0], "harm": spec["bucket"][1]}
            for role, spec in direct[r["id"]]["experts"].items()}}}
        actual = {}
        for arm in (diag.LEGACY, diag.DIRECT_CASCADE, diag.DIRECT_HYBRID,
                    diag.BUCKET_CASCADE, diag.BUCKET_HYBRID, diag.HYBRID, diag.STATIC):
            estimates = bucket if arm in (diag.BUCKET_CASCADE, diag.BUCKET_HYBRID) else direct
            actual[arm] = diag.run_policy(r, estimates, point, 0., tables, arm)
        self.assertEqual((actual[diag.DIRECT_CASCADE]["action"], actual[diag.DIRECT_CASCADE]["role"]), ("CASCADE", 4))
        self.assertEqual((actual[diag.DIRECT_HYBRID]["action"], actual[diag.DIRECT_HYBRID]["role"]), ("BYPASS", 4))
        self.assertEqual((actual[diag.BUCKET_CASCADE]["action"], actual[diag.BUCKET_CASCADE]["role"]), ("CASCADE", 0))
        self.assertEqual((actual[diag.BUCKET_HYBRID]["action"], actual[diag.BUCKET_HYBRID]["role"]), ("KEEP", 0))
        self.assertEqual(actual[diag.LEGACY]["action"], "CASCADE")
        self.assertEqual(actual[diag.STATIC]["action"], "BYPASS")
        self.assertEqual(actual[diag.HYBRID], actual[diag.DIRECT_HYBRID])
        self.assertGreater(actual[diag.DIRECT_CASCADE]["tokens"], actual[diag.DIRECT_HYBRID]["tokens"])
        for arm in diag.POLICIES:
            self.assertEqual(diag.run_policy(r, {}, point, diag.p1.FALLBACK, tables, arm)["action"], "KEEP")

    def test_pool_b_missing_glm_single_never_removes_a_test_row(self):
        val = [row(domain, i, glm=i % 2 == 0) for domain in diag.DOMAIN_TEST for i in range(12)]
        test = [row(domain, 100, complete=False, glm=False) for domain in diag.DOMAIN_TEST]
        test += [row(domain, 103, glm=False) for domain in diag.DOMAIN_TEST]
        point = diag.p1.Point("Pool B", .15, {3: 5, 4: 3, 5: 8})
        lock = diag.control_lock(val, point)
        arms = diag.fixed_outcomes(test, point, lock, 0.)
        self.assertEqual(lock["single_roles"], [4, 5])
        self.assertEqual(lock["validation_coverage"]["single"]["3"], 24)
        self.assertNotIn("Single-New-r3", arms)
        self.assertIn("Last-New-r3", arms)
        self.assertTrue(all(len(values) == len(test) for values in arms.values()))
        self.assertTrue(all(x["role"] == 0 for x in arms["Last-New-r3"][:4]))
        self.assertTrue(all(x["role"] == 3 for x in arms["Last-New-r3"][4:]))

    def test_lock_uses_validation_and_certification_falls_back_on_full_test_denominator(self):
        val = [row(domain, i) for domain in diag.DOMAIN_TEST for i in range(8)]
        test = [row(domain, i, glm=False) for domain in diag.DOMAIN_TEST for i in range(50, 53)]
        point = diag.p1.Point("Pool B", .15, {3: 5, 4: 3, 5: 8})
        locked = {"controls": diag.control_lock(val, point),
                  "policies": {arm: {"selected": {"theta": diag.p1.FALLBACK, "rate": 0}}
                               for arm in diag.POLICIES}}
        summary = diag.evaluate_point(test, dict.fromkeys(diag.POLICIES, {}), point, {}, locked)
        for candidate, deployed in diag.CERTIFIED.items():
            self.assertFalse(summary["paired"][f"{candidate} vs Base"]["passed"])
            scores = summary["results"]["overall"]["scores"]
            self.assertEqual(scores[deployed], scores["Base"])
            self.assertEqual(scores[deployed]["n"], len(test))
        for ref in diag.COMPARATORS:
            self.assertEqual(summary["paired"][f"{diag.HYBRID} vs {ref}"]["n_s"], len(test))
        merged = diag.summarize_seeds([{"points": {point.name: summary}}] * 5)
        stats = merged[point.name]["paired"][f"{diag.HYBRID} vs Base"]
        self.assertEqual(stats["accuracy"]["ties"], 5)
        self.assertEqual(stats["certification_crossings"], 0)


class IsolationTests(unittest.TestCase):
    def test_external_dns_ipv4_ipv6_and_loopback_are_denied(self):
        code = """
import ctypes
import errno
import os
import socket
import diag_iid_pool as diag
import struct

assert not diag.require_isolated_cpu()["loopback_up"]
for family in (socket.AF_INET, socket.AF_INET6):
    try:
        socket.socket(family, socket.SOCK_STREAM)
    except PermissionError:
        pass
    else:
        raise AssertionError(f"Python socket family {family} was allowed")
for host in ("127.0.0.1", "198.51.100.1"):
    try:
        socket.getaddrinfo(host, 9)
    except PermissionError:
        pass
    else:
        raise AssertionError(f"Python DNS call was allowed for {host}")
libc = ctypes.CDLL(None, use_errno=True)
fd = libc.socket(socket.AF_INET, socket.SOCK_DGRAM, 0)
assert fd >= 0
try:
    for address in ("127.0.0.1", "198.51.100.1"):
        sockaddr = struct.pack("=H", socket.AF_INET) + struct.pack("!H", 9) + socket.inet_aton(address) + bytes(8)
        rc = libc.connect(fd, sockaddr, len(sockaddr))
        assert rc == -1 and ctypes.get_errno() in (errno.ENETUNREACH, errno.EHOSTUNREACH)
finally:
    os.close(fd)
"""
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=25)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_formal_output_cannot_target_frozen_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = ["diag_iid_pool.py", "--source", str(root / "source"), "--specialists-run",
                    str(root / "locked"), "--out", str(root / "locked" / "child")]
            with patch.object(sys, "argv", args), patch.object(diag, "require_isolated_cpu", return_value={}):
                with self.assertRaisesRegex(ValueError, "outside the original runs"):
                    diag.main()
            self.assertFalse((root / "locked" / "child").exists())


if __name__ == "__main__":
    unittest.main()
