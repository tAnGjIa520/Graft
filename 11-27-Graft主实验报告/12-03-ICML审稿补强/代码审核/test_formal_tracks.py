import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from build_formal_panel import partition
from collect_experts import peer_index
from eval_graft_v2 import family_signal, head_features, length_matrix
from eval_track2 import compatibility
from phase_gate import read_selection, sha
from prepare_track2 import terminal_role
from probe_local_pool import Model, Service
from train_track2 import grpo_loss


class FormalTest(unittest.TestCase):
    def test_startup_limit_rejects_more_than_600_seconds(self):
        with self.assertRaisesRegex(ValueError, "600 seconds"):
            Service(Model("local", "/frozen", (0,)), "python", ["uuid"], Path("/tmp"), Path("/tmp"),
                    startup_timeout=601)

    def test_blind_read_requires_policy_and_separate_review_receipt(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"splits": {}}))
            with self.assertRaisesRegex(ValueError, "separate signed policy"):
                read_selection(root, "blind")
            policy = root / "policy.json"
            raw = json.dumps({"panel_sha256": sha(manifest.read_bytes())})
            policy.write_text(raw)
            approval = root / "approval.json"
            approval.write_text(json.dumps({"decision": "approved", "phase": "track3-lock"}))
            with self.assertRaisesRegex(ValueError, "release-blind"):
                read_selection(root, "blind", policy=policy, policy_sha=sha(raw.encode()),
                    approval=approval, approval_sha=sha(approval.read_bytes()))

    def test_partition_never_reuses_probe_and_only_has_k3_to_k5(self):
        labels = ("math", "mmlu", "rlpr")
        inputs = {name: [{"question_sha256": hashlib.sha256(f"{name}:{i}".encode()).hexdigest(), "domain": name}
                         for i in range(402)] for name in labels}
        grades = {item["question_sha256"]: (2 if i == 401 else 3 + i % 3)
                  for rows in inputs.values() for i, item in enumerate(rows)}
        dev = {rows[0]["question_sha256"] for rows in inputs.values()}
        results = partition(inputs, dev, grades)
        self.assertEqual(list(map(len, results.values())), [360, 180, 660])
        selected = [r for rows in results.values() for r in rows]
        self.assertEqual(len({r["question_sha256"] for r in selected}), 1200)
        self.assertFalse(dev & {r["question_sha256"] for r in selected})
        self.assertEqual({r["locked_depth"] for r in selected}, {3, 4, 5})

    def test_verifier_family_controls_have_correct_coverage(self):
        self.assertEqual(peer_index(("qwen", "gemma", "qwen"), 0),
                         {"self": 0, "same_family": [2], "cross_family": [1]})
        self.assertEqual(peer_index(("qwen", "gemma", "qwen"), 1)["same_family"], [])
        sample = {"groups": {"self": 0, "same_family": [], "cross_family": [1]},
                  "one_token": [{"yes": -1, "no": -3}, {"yes": None, "no": -1}]}
        self.assertEqual(family_signal(sample, "self"), (2., 1., 1., 1.))
        self.assertEqual(family_signal(sample, "same_family"), (0., 0., 0., 0.))

    def test_symmetric_and_length_head_shapes(self):
        plan, anchor, p = np.zeros((2, 5)), np.zeros((2, 6)), np.full(2, .5)
        self.assertEqual(head_features(plan, anchor, p, p, p).shape, (2, 15))
        self.assertEqual(length_matrix(plan, np.zeros((2, 3)), p).shape, (2, 9))

    def test_terminal_rewrite_preserves_plan_prefix(self):
        old = "model_id = [0, 1, 2]\nsubtasks = ['a', 'b', 'c']\naccess_list = [[], [0], [1]]"
        new = terminal_role(old, 5)
        self.assertEqual(new, old.replace("[0, 1, 2]", "[0, 1, 5]"))
        self.assertEqual(compatibility(new, old), {"valid": True, "prefix_drift": False, "depth": 3})
        self.assertTrue(compatibility(new.replace("'a'", "'other'"), old)["prefix_drift"])
        self.assertFalse(compatibility("invalid", old)["valid"])

    def test_entropy_provides_gradient_when_group_has_no_reward_signal(self):
        selected = torch.tensor([[0, 0, 0, 0]])
        values = torch.tensor([[0.5, 0.5, 0.5, 0.5]])
        current = torch.tensor([[6., -2., -2., -2.]], requires_grad=True)
        old = current.detach().log_softmax(-1).gather(-1, selected)
        grpo_loss(current, old, selected, values).backward()
        self.assertAlmostEqual(float(current.grad.abs().sum()), 0.)
        current.grad.zero_()
        grpo_loss(current, old, selected, values, entropy_bonus=.01).backward()
        self.assertGreater(float(current.grad.abs().sum()), 0.)


if __name__ == "__main__":
    unittest.main()
