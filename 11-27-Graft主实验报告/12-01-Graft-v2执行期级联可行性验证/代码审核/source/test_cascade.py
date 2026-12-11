import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from cache_replay import ReadOnlyResponses, canonical, digest, load_splits
from cascade import (TIERS, THRESHOLDS, check_candidate, choose_threshold, decision_gain, evaluate,
                     execute, fit_cv, make_lock)
from telemetry import LocalVllm, parse_verdict, tier1, tier2, tier3


def arm(calls, correct, answer=None):
    return dict(state="complete", correct=correct, route=calls, calls=calls,
                answers=[] if answer is None else [answer])


def example(ix, name="x"):
    base, last = int(ix % 4 in (1, 2)), int(ix % 4 != 0)
    return dict(id=f"{name}-{ix}", domain=("dapo", "taco", "musique", "logiqa")[ix % 4],
                bands={}, question="Question", probs=[-.3],
                arms={"Base": arm([0], base), "last-API": arm([3], last),
                      "Single-API": arm([3], int(ix % 3 == 1)), "all-API": arm([3], last)},
                bandit={f"a{a:g}-k{k}": arm([3], last) for a in (0., .05, .15, .3) for k in (5, 10)})


def signals(rows):
    return {tier: {row["id"]: dict(uncertainty=(i % 4 - .5), steps=1)
                   for i, row in enumerate(rows)} for tier in TIERS[:3]}


class Tests(unittest.TestCase):
    def test_network_guard_blocks_external_and_disallowed_local(self):
        program = """import socket
from telemetry import install_network_guard
install_network_guard(allow_local=True)
for host, port in [('192.0.2.1', 80), ('127.0.0.1', 18001)]:
    try:
        socket.socket().connect((host, port))
    except PermissionError:
        continue
    raise SystemExit(2)
"""
        subprocess.run([sys.executable, "-c", program], check=True, timeout=10)

    def test_no_paid_worker_even_with_allowed_address(self):
        with patch("telemetry.KEY_FILE") as key, patch.object(LocalVllm, "model_limit", return_value=8192):
            key.read_text.return_value = "fixture"
            client = LocalVllm(limit=1)
        with self.assertRaises(PermissionError):
            client.post(0, "/v1/completions", {"model": "glm-5.3-flash"})
        self.assertEqual(client.requests, 0)

    def test_split_sha_and_overlap(self):
        with tempfile.TemporaryDirectory() as location:
            folder = Path(location)
            preflight = folder / "preflight"
            preflight.mkdir()
            data = {"id": "same", "question": "same", "domain": "dapo"}
            payload = canonical(data) + b"\n"
            settings = {}
            for name in ("graft_train", "graft_val"):
                (preflight / f"{name}.jsonl").write_bytes(payload)
                settings[name] = digest(payload)
            manifest = dict(training_files=settings, sets={name: dict(
                ids_sha=digest(canonical(["same"], compact=False)), domains={"dapo": 1})
                for name in settings})
            (preflight / "split-audit.json").write_bytes(canonical(manifest))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_splits(folder, folder / "absent")
            with patch("cache_replay.MANIFEST_SHA", digest(canonical(manifest))), patch(
                    "cache_replay.SPLITS", dict(graft_train=1, graft_val=1)):
                with self.assertRaisesRegex(ValueError, "leakage"):
                    load_splits(folder, folder / "absent")

    def test_read_only_content_address_and_exact_request(self):
        with tempfile.TemporaryDirectory() as location:
            root = Path(location)
            candidate = ["step2-4dom-v1", "t", 0, "glm-5.3-flash", [],
                         dict(temperature=.2, max_tokens=4096, reasoning_effort="low")]
            address = digest(canonical(candidate))
            parent = root / address[:2]
            parent.mkdir()
            path = parent / f"{address}.json"
            payload = canonical(dict(request=candidate, reply=["hi", "stop", {}, None, "server_final"]))
            path.write_bytes(payload)
            cache = ReadOnlyResponses(root, {"t"})
            self.assertEqual(cache.match(dict(id="t", domain="dapo"), 0, 3, [], 0)["text"], "hi")
            self.assertEqual(path.read_bytes(), payload)

    def test_tier1_does_not_consume_labels_or_domain(self):
        row = example(1)
        row["arms"]["Base"]["answers"] = [dict(text="Maybe <answer>7</answer>\n```python\nx = 7\n```",
                                              finish="stop", usage=dict(completion_tokens=5),
                                              budget=10, terminal="server_final")]
        first = tier1(row)
        self.assertEqual((first["answer_tag"], first["code_ast"], first["budget_ratio"]), (1, 1, .5))
        row.update(domain="unknown", bands={"gold": "different"})
        row["arms"]["Base"]["correct"] ^= 1
        self.assertEqual(first, tier1(row))

    def test_prompt_logprobs_token_alignment(self):
        distribution = {"2": {"logprob": -.2}, "3": {"logprob": -2.}}
        client = Mock()
        client.context_windows = {0: 8192, 1: 16384, 2: 32768}
        client.post.return_value = {"choices": [{"prompt_token_ids": [1, 2],
                                                   "prompt_logprobs": [None, distribution]}]}
        with patch("telemetry.prompt_inputs", return_value=(0, [1, 2], [1], [1], "joined_tokenization")):
            out = tier2(client, example(1))
        self.assertEqual(out["features"]["ans_mean_logprob"], -.2)
        self.assertAlmostEqual(out["features"]["ans_margin_mean"], 1.8)
        self.assertEqual(client.post.call_count, 1)

    def test_local_verifier_targets_next_worker_and_parses_confidence(self):
        client = Mock()
        client.context_windows = {0: 8192, 1: 16384, 2: 32768}
        choice = {"message": {"content": "<verdict>CORRECT</verdict>"}, "logprobs": {"content": [
            {"token": "<verdict>", "logprob": -.05},
            {"token": "CORRECT", "logprob": -.2, "top_logprobs": [
                {"token": "CORRECT", "logprob": -.2}, {"token": "INCORRECT", "logprob": -2.2}]}]}}
        client.post.return_value = {"choices": [choice]}
        row = example(2)
        row["arms"]["Base"]["answers"] = [{"text": "candidate"}]
        with patch("telemetry.tokenizer") as tokenizer:
            tokenizer.return_value.apply_chat_template.return_value = {"input_ids": [1, 2, 3]}
            out = tier3(client, row)
        self.assertEqual(client.post.call_args.args[0], 1)
        self.assertEqual(out["features"], dict(verdict=1, verdict_margin=2., verdict_token_logprob=-.2))
        self.assertIsNone(parse_verdict({"message": {"content": "unparseable"}})["verdict"])
        self.assertTrue(check_candidate(TIERS[3], .20))
        self.assertTrue(check_candidate(TIERS[3], .80))
        self.assertFalse(check_candidate(TIERS[3], .81))

    def test_verdict_finds_final_tag_after_reasoning(self):
        prefix = "I checked a boundary case. <verdict>correct</verdict> It fails. <verdict>"
        choice = {"message": {"content": prefix + "incorrect</verdict>"}, "logprobs": {"content": [
            {"token": prefix, "logprob": -.7},
            {"token": "incorrect", "logprob": -.3, "top_logprobs": [
                {"token": "correct", "logprob": -1.8}, {"token": "incorrect", "logprob": -.3}]}]}}
        result = parse_verdict(choice)
        self.assertEqual(result, dict(verdict=0, verdict_margin=-1.5, verdict_token_logprob=-.3))

    def test_context_limit_metadata_and_overflow(self):
        from telemetry import MODELS
        limits = (1024, 2048, 4096)
        with patch("telemetry.KEY_FILE") as key, patch.object(LocalVllm, "_request") as request:
            key.read_text.return_value = "fixture"
            request.side_effect = [dict(data=[dict(id=model, max_model_len=limit)])
                                   for model, limit in zip(MODELS, limits)]
            client = LocalVllm()
        self.assertEqual(list(client.context_windows.values()), list(limits))
        self.assertEqual(request.call_count, 3)
        self.assertTrue(all(call.args[1:3] == ("GET", "/v1/models") for call in request.call_args_list))
        with patch.object(client, "post") as post, patch(
                "telemetry.prompt_inputs", return_value=(0, [1] * 1022, [1], [1], "joined")), patch(
                "telemetry.tokenizer") as tokenizer:
            tokenizer.return_value.apply_chat_template.return_value = {"input_ids": [1] * 1536}
            row = example(2)
            row["arms"]["Base"]["answers"] = [{"text": "candidate"}]
            self.assertEqual(tier2(client, row), dict(state="context_overflow", features={}))
            self.assertEqual(tier3(client, row), dict(state="context_overflow", features={}))
            post.assert_not_called()

    def test_cost_and_gate_uses_actual_utility(self):
        row = example(2)
        self.assertEqual(execute(row, (True, .1), 0., 5)["cost"], 7)
        self.assertEqual(execute(row, (False, .1), 0., 5)["cost"], 6)
        self.assertEqual(execute(row, (True, .1), THRESHOLDS[-1], 5)["cost"], 1)
        self.assertAlmostEqual(decision_gain(.4, .5, .1, 1, 0, .15, 5), .85 * .26 - .03)
        self.assertAlmostEqual(decision_gain(.4, .5, .1, 24, 1, .15, 5), .85 * .26)
        harmful = [example(2, str(i)) for i in range(200)]
        harmful[0]["arms"]["last-API"]["correct"] = 0
        lock = choose_threshold(harmful, [(True, .2)] * 200, .15, 5)
        self.assertEqual(lock["selected"]["threshold"], THRESHOLDS[-1])

    def test_385_full_pipeline(self):
        train, val, blind = [[example(i, name) for i in range(n)]
                             for name, n in (("train", 400), ("val", 200), ("blind", 385))]
        lock = make_lock(train, val, signals(train), signals(val))
        result = evaluate(blind, signals(blind), lock, np.random.default_rng(731).permutation(385))
        group = result["comparisons"]["a0.15-k5"]
        self.assertEqual(len(result["comparisons"]), 8)
        self.assertEqual(group["scores"]["overall"]["stats"]["Base"]["n"], 385)
        self.assertTrue(group["scores"]["overall"]["pareto"])
        self.assertEqual(len(group["paired"]), 4)
        self.assertEqual(group["paired"][TIERS[0]]["last-API"]["utility_cs"]["n_s"], 385)
        self.assertEqual(result["calibration"][TIERS[0]]["overall"]["n"], 385)
        curve = result["diagnostic_threshold_curve"]["a0.15-k5"][TIERS[0]]
        self.assertEqual(len(curve["points"]), len(THRESHOLDS))
        selected = str(lock["selections"]["a0.15-k5"][TIERS[0]]["selected"]["threshold"])
        self.assertEqual(curve["points"][selected], group["scores"]["overall"]["stats"][TIERS[0]])
        json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
