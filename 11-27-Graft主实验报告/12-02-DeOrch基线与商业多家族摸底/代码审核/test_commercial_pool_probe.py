"""Synthetic network-free tests of payload, budgets, transport and paired reporting."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx

import commercial_pool_probe as probe


old = probe.old


def fixtures():
    items = []
    for i in range(old.TASK_CAP):
        domain = old.DOMAINS[i // old.PER_DOMAIN]
        task = {"id": f"fake-{i}", "domain": domain}
        payload = old.request_payload(domain, [{"role": "user", "content": f"synthetic {i}"}])
        key = old.cache_key(task, 0, payload, "fixed-gateway")
        items.append(old.Target(task, 0, payload, key, {"correct": 1}, {"correct": 0}))
    signature = old.digest(old.canonical([t.key for t in items]))
    return items, signature


def ok(body_model="canonical-model"):
    return {"model": body_model, "choices": [{"message": {"content": "5"}, "finish_reason": "stop"}],
            "usage": {"completion_tokens": 1}}


class SmokeTests(unittest.TestCase):
    def test_six_requests_and_safe_fallback_on_explicit_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            ledger = probe.SmokeLedger(directory, "fixed-gateway")
            requests = []
            secret = "sk-synthetic-secret-value"

            def response(request):
                payload = json.loads(request.content)
                requests.append(payload)
                model = payload["model"]
                if model == probe.MODELS[1]:
                    return httpx.Response(400, json={"error": {"param": "reasoning_effort",
                                                              "message": f"Unsupported field. Bearer {secret}"}})
                if model == probe.MODELS[2]:
                    raise httpx.ReadTimeout("private transport body", request=request)
                if model == probe.MODELS[3]:
                    return httpx.Response(400, json={"error": {"param": "temperature",
                                                              "message": "Invalid temperature with reasoning_effort"}})
                if model == probe.MODELS[4]:
                    return httpx.Response(200, json=ok(secret))
                return httpx.Response(200, json=ok())

            with httpx.Client(transport=httpx.MockTransport(response)) as client:
                send = lambda body: client.post("http://mock.invalid/v1/chat/completions", json=body)
                first = probe.run_smoke(ledger, send, old.ReplyDecoder(secret))
                after = probe.run_smoke(probe.SmokeLedger(directory, "fixed-gateway"), send, old.ReplyDecoder(secret))
            self.assertEqual(first, after)
            self.assertEqual(first["http_attempts_reserved"], 6)
            self.assertEqual(first["successful_completions"], 3)
            self.assertEqual(tuple(r["model"] for r in requests), probe.MODELS)
            self.assertTrue(all(r["max_tokens"] == 32 and r["reasoning_effort"] == "low" for r in requests))
            self.assertEqual(first["models"][probe.MODELS[1]]["suggested_pilot_reasoning_mode"], "none")
            self.assertIsNone(first["models"][probe.MODELS[3]]["suggested_pilot_reasoning_mode"])
            self.assertIsNone(first["models"][probe.MODELS[4]]["model_returned"])
            self.assertNotIn(secret, json.dumps(first))
            self.assertNotIn("private transport body", json.dumps(first))

    def test_reservation_survives_crash_and_duplicate_reservations_are_atomic(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            ledger = probe.SmokeLedger(directory, "fixed-gateway")
            model = probe.MODELS[0]
            with ThreadPoolExecutor(max_workers=6) as pool:
                results = list(pool.map(ledger.reserve, [model] * 12))
            self.assertEqual(sum(results), 1)
            with self.assertRaises(ValueError):
                probe.SmokeLedger(directory, "different-gateway")
            after = probe.SmokeLedger(directory, "fixed-gateway")
            self.assertFalse(after.reserve(model))
            self.assertEqual(after.receipts()[model], {"state": "reserved_unknown"})
            with self.assertRaises(ValueError):
                after.reserve("outside-candidates")

    def test_old_ledger_tree_and_linked_files_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            previous = root / "previous"
            previous.mkdir()
            (previous / old.DB_NAME).touch()
            with self.assertRaises(ValueError):
                probe.prepare_root(previous / "new", [])
            fresh = probe.prepare_root(root / "new", [previous])
            self.assertEqual(probe.prepare_root(root / "new", [previous]), fresh)
            (fresh / "smoke").symlink_to(previous, target_is_directory=True)
            with self.assertRaises(ValueError):
                probe.child(fresh, "smoke")
            (fresh / probe.SMOKE_DB).hardlink_to(previous / old.DB_NAME)
            with self.assertRaises(ValueError):
                probe.SmokeLedger(fresh, "fixed-gateway")
            self.assertEqual((previous / old.DB_NAME).stat().st_size, 0)


class PilotTests(unittest.TestCase):
    def test_frozen_sample_and_four_field_mode_preserve_exact_messages_and_ceiling(self):
        original, signature = fixtures()
        with patch.object(old, "SAMPLE_SHA", signature):
            low = probe.transform_targets(original, probe.MODELS[0], "low", "fixed-gateway")
            no_effort = probe.transform_targets(original, probe.MODELS[0], "none", "fixed-gateway")
            other = probe.transform_targets(original, probe.MODELS[1], "low", "fixed-gateway")
            with self.assertRaises(ValueError):
                probe.transform_targets(list(reversed(original)), probe.MODELS[0], "low", "fixed-gateway")
        for base, keep, drop, alternative in zip(original, low, no_effort, other, strict=True):
            self.assertEqual(drop.payload, {k: keep.payload[k] for k in ("max_tokens", "temperature", "messages", "model")})
            self.assertIs(keep.payload["messages"], base.payload["messages"])
            self.assertEqual(keep.payload["max_tokens"], base.payload["max_tokens"])
            self.assertEqual(len({base.key, keep.key, drop.key, alternative.key}), 4)

    def test_per_model_budget_caps_at_96_and_mode_cannot_reset_it(self):
        original, signature = fixtures()
        with (tempfile.TemporaryDirectory() as tmp, patch.object(old, "SAMPLE_SHA", signature)):
            path = Path(tmp) / probe.PILOT_DB
            low = probe.transform_targets(original, probe.MODELS[0], "low", "fixed-gateway")
            no_effort = probe.transform_targets(original, probe.MODELS[0], "none", "fixed-gateway")
            keys = [t.key for t in low]
            ledger = old.ProbeCache(path, keys)
            for key in keys:
                ledger.complete(ledger.reserve(key), "transient", 503, 1.)
            for key in keys[:16]:
                ledger.complete(ledger.reserve(key), "completed", 200, 1.)
            with self.assertRaises(old.BudgetStop):
                ledger.reserve(keys[16])
            self.assertEqual(ledger.audit()["http_attempts"], 96)
            with self.assertRaises(ValueError):
                old.ProbeCache(path, [t.key for t in no_effort])
            self.assertEqual(old.ProbeCache(path, keys).audit()["http_attempts"], 96)

    def test_original_grader_transport_refusal_and_four_workers(self):
        original, signature = fixtures()
        with tempfile.TemporaryDirectory() as tmp, patch.object(old, "SAMPLE_SHA", signature):
            targets = probe.transform_targets(original, probe.MODELS[0], "none", "fixed-gateway")
            ledger = old.ProbeCache(Path(tmp) / probe.PILOT_DB, [item.key for item in targets])
            seen = []

            def respond(request):
                payload = json.loads(request.content)
                seen.append(payload)
                if payload["messages"][0]["content"] == "synthetic 0":
                    return httpx.Response(400, json={"error": {"code": "1301",
                                                              "message": "provider content-filter Bearer sk-synthetic-42"}})
                return httpx.Response(200, json=ok())

            with httpx.Client(transport=httpx.MockTransport(respond)) as client:
                def send(body):
                    return client.post("http://mock.invalid/v1/chat/completions", json=body)
                session = old.Probe(ledger, send, lambda task, text: int(text == "5"),
                                    old.ReplyDecoder("sk-synthetic-42"))
                with ThreadPoolExecutor(max_workers=old.CONCURRENCY) as pool:
                    outputs = list(pool.map(session.run, targets))
                with ThreadPoolExecutor(max_workers=old.CONCURRENCY) as pool:
                    repeated = list(pool.map(session.run, targets))
            self.assertEqual(old.CONCURRENCY, 4)
            self.assertEqual(len(seen), 80)
            self.assertTrue(all("reasoning_effort" not in body for body in seen))
            self.assertEqual(outputs[0][0]["correct"], 0)
            self.assertEqual(outputs[1][0]["correct"], 1)
            self.assertTrue(all(hit for _, hit, _ in repeated))
            self.assertNotIn("Bearer", json.dumps(ledger.get(targets[0].key)))

    def test_signed_reference_and_previous_receipt_align_exact_same_rows(self):
        original, signature = fixtures()
        with tempfile.TemporaryDirectory() as tmp, patch.object(old, "SAMPLE_SHA", signature):
            path = Path(tmp) / "results.json"
            rows = [{"id": t.task["id"], "domain": t.task["domain"], "cache_key": t.key, "base": t.base, "glm": t.glm,
                     "deepseek": {"correct": 1} if i < 77 else None} for i, t in enumerate(original)]
            blob = old.canonical({"rows": rows})
            path.write_bytes(blob)
            with patch.object(probe, "REFERENCE_SHA", old.digest(blob)):
                self.assertEqual(sum(probe.valid(r) for r in probe.pinned_deepseek(path, original).values()), 77)
            rows[0]["glm"] = {"correct": 1}
            changed = old.canonical({"rows": rows})
            path.write_bytes(changed)
            with patch.object(probe, "REFERENCE_SHA", old.digest(changed)), self.assertRaises(ValueError):
                probe.pinned_deepseek(path, original)

            model = probe.MODELS[1]
            targets = probe.transform_targets(original, model, "none", "fixed-gateway")
            keys = [t.key for t in targets]
            receipt = {"protocol": probe.PROTOCOL, "sample_sha256": signature, "model": model,
                       "gateway_sha256": "fixed-gateway", "reasoning_mode": "none", "http_attempts": 80,
                       "request_keys_sha256": old.digest(old.canonical(keys)),
                       "rows": [{"id": t.task["id"], "domain": t.task["domain"], "cache_key": t.key,
                                 "result": {"correct": 0}} for t in targets]}
            path.write_bytes(old.canonical(receipt))
            self.assertEqual(len(probe.receipt_rows(path, original, model, "fixed-gateway")), 80)
            receipt["rows"].reverse()
            path.write_bytes(old.canonical(receipt))
            with self.assertRaises(ValueError):
                probe.receipt_rows(path, original, model, "fixed-gateway")

    def test_common_and_pairwise_scopes_preserve_missing_results(self):
        a, b = probe.MODELS[:2]
        names = ("Base", "Last-GLM-5.3-flash (low)", "Last-DeepSeek-flash (low)", a, b)
        values = [(0, 0, 0, 1, 0), (1, 1, 1, 0, 1), (0, 0, None, 0, 1), (0, 0, 1, None, 0)]
        panel = [{"domain": "taco" if i < 3 else "logiqa", "arms": {
            name: ({"correct": value, "elapsed_s": None if name == "Base" else 2, "usage": {"completion_tokens": 4}}
                   if value is not None else None)
            for name, value in zip(names, pair, strict=True)}} for i, pair in enumerate(values)]
        data = probe.summary(panel, (a, b))
        overall = data["overall"]
        self.assertEqual(overall["common_n"], 2)
        self.assertEqual(overall["available_per_arm"][b]["n"], 4)
        self.assertEqual(overall["common_expert_unique"][a], 1)
        self.assertEqual(overall["common_expert_unique"][b], 0)
        self.assertEqual(overall["common_expert_union"], 2)
        self.assertEqual(overall["common_per_arm"]["Base"]["elapsed_s"]["observed_n"], 0)
        self.assertEqual(overall["common_per_arm"][a]["completion_tokens"]["mean"], 4)
        pair = next(p for p in overall["pairwise"] if p["left"] == a and p["right"] == b)
        self.assertEqual((pair["paired_n"], pair["left_only"], pair["right_only"], pair["union_correct"]), (3, 1, 2, 3))
        self.assertIsNone(data["logiqa"]["common_per_arm"][b]["accuracy"])


if __name__ == "__main__":
    unittest.main()
